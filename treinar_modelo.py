"""Reconstrução do treinamento V2 descrito no TG (seções 3.5–3.7 e 5.3).
Não é o script histórico original. Mantém o modelo publicado intacto.
Base: Ariza-Garzón et al. (2024), DOI 10.5281/zenodo.11295916, CC BY 4.0.
"""
import argparse
import hashlib
import json
import math
import platform
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
import sklearn
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             brier_score_loss, log_loss, roc_curve)
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

RAIZ = Path(__file__).resolve().parent
ARQUIVO = 'LC_loans_granting_model_dataset.csv'
URL = 'https://zenodo.org/records/11295916/files/' + ARQUIVO + '?download=1'
SHA256 = '207d65b2712f775a91404496ab27c786ac0da6b0f977f849e6d5d8149e925acc'
SEMENTE = 42
PARTICOES = {'treino': range(2007, 2013), 'selecao': [2013],
             'calibracao': [2014], 'teste': [2015]}
ESPERADO = {'treino': (95898, 15075), 'selecao': (134804, 21024),
            'calibracao': (223102, 41161), 'teste': (375543, 75802)}


def sha256(caminho):
    h = hashlib.sha256()
    with caminho.open('rb') as f:
        for bloco in iter(lambda: f.read(1024 * 1024), b''):
            h.update(bloco)
    return h.hexdigest()


def obter_base(caminho):
    if not caminho.exists():
        caminho.parent.mkdir(parents=True, exist_ok=True)
        parcial = caminho.with_suffix('.part')
        print('Baixando a base pública do Zenodo...')
        urlretrieve(URL, parcial)
        if sha256(parcial) != SHA256:
            parcial.unlink()
            raise ValueError('O download não corresponde à base original.')
        parcial.replace(caminho)
    if sha256(caminho) != SHA256:
        raise ValueError('SHA-256 diferente da base documentada no TG. Confira o CSV original.')
    return caminho


def preparar_dados(caminho):
    # Os nomes são os da curadoria Zenodo; tolera diferenças apenas de maiúsculas.
    cabecalho = pd.read_csv(caminho, nrows=0).columns
    nomes = {c.strip().lower(): c for c in cabecalho}
    campos = ['id', 'issue_d', 'revenue', 'loan_amnt', 'default']
    if not set(campos).issubset(nomes):
        raise ValueError(f'Colunas esperadas: {campos}. Encontradas: {list(cabecalho)}')
    df = pd.read_csv(caminho, usecols=[nomes[c] for c in campos],
                     dtype={nomes['id']: 'string'})
    df = df.rename(columns={nomes[c]: c for c in campos})
    for c in ('revenue', 'loan_amnt', 'default'):
        df[c] = pd.to_numeric(df[c], errors='coerce')
    # Aceita datas ISO, mês-ano e outros formatos interpretáveis pelo pandas.
    datas = pd.to_datetime(df['issue_d'], format='mixed', errors='coerce')
    df['ano'] = datas.dt.year
    valido = (df['id'].notna() & df['ano'].notna() &
              np.isfinite(df['revenue']) & (df['revenue'] > 0) &
              np.isfinite(df['loan_amnt']) & (df['loan_amnt'] > 0) &
              df['default'].isin([0, 1]))
    invalidos = int((~valido).sum())
    duplicados = int(df.loc[valido, 'id'].duplicated().sum())
    if len(df) != 1347681 or invalidos or duplicados:
        raise ValueError(f'Dados divergentes do artigo: {len(df)=}, {invalidos=}, {duplicados=}')
    df['ratio'] = df['loan_amnt'] / df['revenue']
    partes = {}
    for nome, anos in PARTICOES.items():
        p = df[df['ano'].isin(anos)]
        X = p[['ratio']].to_numpy(dtype=np.float64)
        y = p['default'].to_numpy(dtype=np.int64)
        if (len(y), int(y.sum())) != ESPERADO[nome]:
            raise ValueError(f'Partição {nome} divergente: {len(y)}, {y.sum()}')
        partes[nome] = (X, y)
    fora = df.loc[df['ano'] > 2015, 'ano'].value_counts().sort_index()
    return partes, {str(int(k)): int(v) for k, v in fora.items()}


def metricas(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return {'n': len(y), 'eventos': int(y.sum()), 'taxa_evento': float(y.mean()),
            'auc': float(roc_auc_score(y, p)),
            'average_precision': float(average_precision_score(y, p)),
            'brier': float(brier_score_loss(y, p)),
            'log_loss': float(log_loss(y, p, labels=[0, 1])),
            'ks': float(np.max(tpr - fpr))}


def selecionar_arvore(partes):
    X, y = partes['treino']
    Xs, ys = partes['selecao']
    minimo = max(500, math.ceil(0.02 * len(y)))
    candidatos, resultados = [], []
    for profundidade in (2, 3):
        arvore = DecisionTreeClassifier(max_depth=profundidade, criterion='log_loss',
                                        random_state=SEMENTE, min_samples_leaf=minimo,
                                        monotonic_cst=[1])
        arvore.fit(X, y)
        m = metricas(ys, arvore.predict_proba(Xs)[:, 1])
        nome = f'arvore_profundidade_{profundidade}'
        resultados.append({'nome': nome, 'treino': metricas(y, arvore.predict_proba(X)[:, 1]),
                           'selecao': m})
        candidatos.append((m['log_loss'], arvore, nome))
    # Comparadores, nunca candidatos à implantação. Convenção reconstruída:
    # perda média + lambda/2 * ||w||²; C = 1/(n*lambda) no sklearn.
    escala = StandardScaler().fit(np.log1p(X))
    Z, Zs = escala.transform(np.log1p(X)), escala.transform(np.log1p(Xs))
    for l2 in (0.01, 1.0):
        lr = LogisticRegression(C=1/(len(y)*l2), solver='lbfgs',
                                max_iter=1000, tol=1e-10, random_state=SEMENTE)
        lr.fit(Z, y)
        resultados.append({'nome': f'logistica_l2_{l2}',
                           'treino': metricas(y, lr.predict_proba(Z)[:, 1]),
                           'selecao': metricas(ys, lr.predict_proba(Zs)[:, 1])})
    _, melhor, nome = min(candidatos, key=lambda c: c[0])
    return melhor, nome, minimo, resultados


def calibrar(arvore, X, y):
    # Ajuste não regularizado de sigmoide sobre logit, com a >= 0.
    # Agrupa valores iguais para calcular a mesma perda por contrato.
    z = logit(np.clip(arvore.predict_proba(X)[:, 1], 1e-8, 1 - 1e-8))
    valores, grupos = np.unique(z, return_inverse=True)
    n = np.bincount(grupos)
    eventos = np.bincount(grupos, weights=y)

    def objetivo(params):
        a, b = params
        s = a * valores + b
        perda = np.sum(n * np.logaddexp(0, s) - eventos * s) / len(y)
        erro = n * expit(s) - eventos
        grad = np.array([np.dot(erro, valores), erro.sum()]) / len(y)
        return perda, grad

    r = minimize(objetivo, [1., 0.], jac=True, method='L-BFGS-B',
                 bounds=[(0, None), (None, None)],
                 options={'ftol': 1e-14, 'gtol': 1e-10, 'maxiter': 1000})
    if not r.success:
        raise RuntimeError(f'Falha na calibração: {r.message}')
    return tuple(map(float, r.x))


def prever(arvore, X, a, b):
    return expit(a * logit(np.clip(arvore.predict_proba(X)[:, 1], 1e-8, 1-1e-8)) + b)


def bootstrap_auc(y, p):
    # Reamostragem por contrato com reposição; usa 100 amostras.
    rng = np.random.default_rng(SEMENTE)
    valores = []
    for _ in range(100):
        idx = rng.integers(0, len(y), size=len(y))
        valores.append(roc_auc_score(y[idx], p[idx]))
    return np.quantile(valores, [0.025, 0.975]).tolist()


def curva_calibracao(y, p):
    pontos = []
    for prob in np.unique(p):
        grupo = y[p == prob]
        n, eventos = len(grupo), int(grupo.sum())
        obs = eventos / n
        z = 1.959963984540054
        centro = (obs + z*z/(2*n))/(1+z*z/n)
        margem = z * math.sqrt(obs*(1-obs)/n + z*z/(4*n*n))/(1+z*z/n)
        pontos.append({'previsto': float(prob), 'observado': obs, 'n': n,
                       'eventos': eventos, 'ic95_wilson': [centro-margem, centro+margem]})
    return pontos


def exportar_nos(arvore):
    t = arvore.tree_
    return [{'id': j, 'limite_ratio': None if t.children_left[j] == -1 else float(t.threshold[j]),
             'esquerda': int(t.children_left[j]), 'direita': int(t.children_right[j]),
             'p_bruta': float(t.value[j, 0, 1]/t.value[j, 0].sum()),
             'n': int(t.n_node_samples[j])} for j in range(t.node_count)]


def comparar(modelo, relatorio, original):
    ref = original['modelo']
    nos = modelo['nodes']
    estrutura = len(nos) == len(ref['nodes']) and all(
        all(a[k] == b[k] for k in ('id', 'esquerda', 'direita', 'n')) and
        (a['limite_ratio'] == b['limite_ratio']) and
        math.isclose(a['p_bruta'], b['p_bruta'], abs_tol=1e-12)
        for a, b in zip(nos, ref['nodes']))
    return {'estrutura_e_probabilidades_brutas': estrutura,
            'diferencas_calibracao': {k: modelo['calibracao'][k]-ref['calibracao'][k] for k in ('a','b')},
            'diferenca_limiar': modelo['limiar_revisao']-ref['limiar_revisao'],
            'diferencas_dominio': {k: modelo['limites_ratio'][k]-ref['limites_ratio'][k] for k in ('min','max')},
            'diferencas_metricas_teste': {k: relatorio['resultados']['teste'][k]-original['relatorio']['resultados']['teste'][k]
                                         for k in ('auc','average_precision','brier','log_loss','ks')},
            'aviso': 'Compare valores completos; artefato histórico não foi substituído.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, default=RAIZ/'dados'/ARQUIVO)
    parser.add_argument('--saida', type=Path, default=RAIZ/'treinamento_resultados')
    args = parser.parse_args()
    caminho = obter_base(args.csv)
    partes, fora = preparar_dados(caminho)
    arvore, nome, minimo, selecao = selecionar_arvore(partes)
    a, b = calibrar(arvore, *partes['calibracao'])
    probs = {k: prever(arvore, X, a, b) for k, (X, y) in partes.items()}
    limiar = float(np.quantile(probs['calibracao'], 0.90))
    qmin, qmax = np.quantile(partes['treino'][0][:, 0], [0.005, 0.995])
    cal = {'metodo': 'Sigmoide no logit da probabilidade bruta, inclinação não negativa',
           'a': a, 'b': b, 'ano': 2014}
    limites = {'min': float(qmin), 'max': float(qmax), 'criterio': 'Quantis 0,5% e 99,5% do treinamento'}
    alvo = {'nome': 'default', 'evento': 'Charged Off na curadoria; 0 = Fully Paid e 1 = default',
            'nao_e': 'Aprovação bancária, prazo fixo de 90 dias ou probabilidade validada no Brasil'}
    modelo = {'tipo': 'arvore_monotonica_calibrada', 'nodes': exportar_nos(arvore),
              'calibracao': cal, 'limites_ratio': limites, 'limiar_revisao': limiar,
              'alvo': alvo, 'fonte_sha256': SHA256,
              'regra_participacao': 'Somente apoio didático no crédito pessoal não consignado; demais modalidades sem inferência.'}
    yt = partes['teste'][1]
    relatorio = {'ambiente': {'python': platform.python_version(), 'sklearn': sklearn.__version__,
                              'numpy': np.__version__, 'pandas': pd.__version__},
                 'fonte': {'doi': '10.5281/zenodo.11295916', 'licenca': 'CC BY 4.0', 'sha256': SHA256,
                           'linhas_originais': 1347681, 'linhas_invalidas_excluidas': 0, 'ids_duplicados': 0},
                 'alvo': alvo, 'entrada': 'loan_amnt / revenue',
                 'particoes': {k: {'anos': list(PARTICOES[k]), 'n': len(y), 'eventos': int(y.sum())}
                               for k, (X,y) in partes.items()},
                 'anos_fora_do_protocolo': fora, 'selecao': selecao, 'modelo_selecionado': nome,
                 'parametros': {'profundidade': arvore.get_depth(), 'minimo_folha': minimo,
                                'monotonic_cst': [1], 'criterio': 'log_loss', 'semente': SEMENTE},
                 'calibracao': cal, 'limites_ratio': limites,
                 'resultados': {k: metricas(y, probs[k]) for k, (X,y) in partes.items()},
                 'baseline_teste': metricas(yt, np.full(len(yt), partes['calibracao'][1].mean())),
                 'auc_ic95_bootstrap': bootstrap_auc(yt, probs['teste']),
                 'bootstrap': {'replicacoes': 100, 'unidade': 'registro', 'semente': SEMENTE},
                 'curva_calibracao_teste': curva_calibracao(yt, probs['teste']),
                 'limiar_revisao': {'valor': limiar, 'regra': 'Estritamente acima do percentil 90 de calibração',
                                    'fracao_acima_calibracao': float(np.mean(probs['calibracao'] > limiar)),
                                    'fracao_acima_teste': float(np.mean(probs['teste'] > limiar))}}
    args.saida.mkdir(parents=True, exist_ok=True)
    ref = RAIZ/'dados_projeto.json'
    saidas = {'arvore_decisao.json': modelo, 'relatorio_treinamento.json': relatorio}
    if ref.exists():
        original = json.loads(ref.read_text(encoding='utf-8'))
        saidas['comparacao_original.json'] = comparar(modelo, relatorio, original)
    for arquivo, dados in saidas.items():
        (args.saida/arquivo).write_text(json.dumps(dados, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps(relatorio['resultados']['teste'], indent=2))
    print('Arquivos gerados em:', args.saida)
    print('O modelo original em dados_projeto.json não foi alterado.')


if __name__ == '__main__':
    main()
