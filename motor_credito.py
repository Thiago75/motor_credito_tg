"""Motor experimental de decisão de crédito — TG, ESEG, 2026.
Implementação em Python do motor de regras e da árvore de decisão.
Pré-análise acadêmica, não concessão real nem consulta a birôs.
"""
import json
import math
import struct
from pathlib import Path


def carregar_dados(caminho=None):
    """Carrega o modelo, as modalidades e as taxas de referência do projeto."""
    caminho = Path(caminho) if caminho else Path(__file__).with_name('dados_projeto.json')
    return json.loads(caminho.read_text(encoding='utf-8'))


def _numero(v):
    return type(v) in (int, float) and math.isfinite(v)


def _inteiro(v):
    return _numero(v) and v == int(v)


def arredondar(v):
    # Mesmo arredondamento do núcleo JS, inclusive para saldos negativos.
    return math.floor(v * 100 + .5 + 1e-9) / 100


def _float32(v):
    # Equivalente a Math.fround; a árvore foi treinada com essa precisão.
    try:
        return struct.unpack('f', struct.pack('f', v))[0]
    except OverflowError:
        return math.copysign(math.inf, v)


def _sigmoide(s):
    return 1 / (1 + math.exp(-s)) if s >= 0 else math.exp(s) / (1 + math.exp(s))


def prever(ratio, modelo):
    """Percorre a árvore exportada e aplica a calibração de 2014."""
    if not _numero(ratio) or ratio < 0:
        raise ValueError('Razão inválida.')
    nos = modelo['nodes']
    no, caminho, vistos = nos[0], [], set()
    r32 = _float32(ratio)
    while no['limite_ratio'] is not None:
        if no['id'] in vistos or len(vistos) > len(nos):
            raise ValueError('Árvore inválida.')
        vistos.add(no['id'])
        esquerda = r32 <= no['limite_ratio']
        caminho.append({'limite': no['limite_ratio'], 'operador': '≤' if esquerda else '>', 'no': no['id']})
        ramo = no['esquerda'] if esquerda else no['direita']
        if not 0 <= ramo < len(nos):
            raise ValueError('Ramo ausente.')
        no = nos[ramo]
    bruta = max(1e-8, min(1 - 1e-8, no['p_bruta']))
    a, b = modelo['calibracao']['a'], modelo['calibracao']['b']
    probabilidade = _sigmoide(a * math.log(bruta / (1 - bruta)) + b)
    limites = modelo['limites_ratio']
    return {'probabilidade': probabilidade, 'bruta': no['p_bruta'], 'folha': no['id'],
            'n_treino': no['n'], 'caminho': caminho, 'ratio': ratio,
            'fora_dominio': ratio < limites['min'] or ratio > limites['max']}


def financiamento(valor, n, taxa, sistema='PRICE'):
    """Calcula o fluxo em centavos inteiros; taxa em percentual mensal."""
    if (not _numero(valor) or valor <= 0 or not _inteiro(n) or not 1 <= n <= 420
            or not _numero(taxa) or not 0 <= taxa <= 20 or sistema not in ('PRICE', 'SAC')):
        raise ValueError('Parâmetros de financiamento inválidos.')
    n = int(n)
    principal = math.floor(valor * 100 + .5 + 1e-9)
    i = taxa / 100
    fixa = principal / n if i == 0 else principal * i / (-math.expm1(-n * math.log1p(i)))
    pagamento_fixo = math.floor(fixa + .5 + 1e-9)
    amort_sac = principal // n
    saldo, total, juros_total = principal, 0, 0
    fluxo = []
    for mes in range(1, n + 1):
        juros = math.floor(saldo * i + .5 + 1e-9)
        if mes == n:
            amort = saldo
        elif sistema == 'SAC':
            amort = amort_sac
        else:
            amort = min(saldo, pagamento_fixo - juros)
        if amort <= 0 and saldo > 0:
            raise ValueError('Valor, taxa e prazo não amortizam o principal com precisão de centavos. Revise essas premissas.')
        amort = min(saldo, amort)
        prestacao = juros + amort
        saldo -= amort
        total += prestacao
        juros_total += juros
        fluxo.append({'mes': mes, 'prestacao': prestacao / 100, 'juros': juros / 100,
                      'amortizacao': amort / 100, 'saldo': saldo / 100})
    return {'primeira': fluxo[0]['prestacao'], 'ultima': fluxo[-1]['prestacao'],
            'maior': max(x['prestacao'] for x in fluxo), 'total': total / 100,
            'juros': juros_total / 100, 'fluxo': fluxo, 'sistema': sistema}


def teto_valor(parcela, n, taxa, sistema):
    """Valor indicativo da regra de 30%, com a busca do núcleo original."""
    if parcela <= 0:
        return 0
    parcela = math.floor(parcela * 100) / 100
    i = taxa / 100
    if sistema == 'SAC':
        valor = parcela / (1 / n + i)
    elif i == 0:
        valor = parcela * n
    else:
        valor = parcela * (-math.expm1(-n * math.log1p(i))) / i
    lo, hi = 0, max(0, math.floor(valor * 100 + 1e-8))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        try:
            cabe = financiamento(mid / 100, n, taxa, sistema)['maior'] <= parcela
        except ValueError:
            cabe = False
        if cabe:
            lo = mid
        else:
            hi = mid - 1
    return lo / 100


def analisar(entrada, dados=None):
    """Aplica as regras explicáveis e retorna o resultado completo em dicionário.

    Campos opcionais ausentes ou None são desconhecidos, não zeros.
    Uma restrição prevalece sobre qualquer pedido de revisão.
    """
    if dados is None:
        dados = carregar_dados()
    p = next((p for p in dados['produtos'] if p['id'] == entrada.get('produto')), None)
    if p is None:
        raise ValueError('Modalidade inválida.')
    renda, valor = entrada.get('renda'), entrada.get('valor')
    n = p['prazo'] if entrada.get('prazo') is None else entrada['prazo']
    if not _numero(renda) or not .01 <= renda <= 1e8:
        raise ValueError('Informe um salário mensal de pelo menos R$ 0,01, até R$ 100 milhões.')
    if not _numero(valor) or not 100 <= valor <= 1e8:
        raise ValueError('Informe um valor solicitado entre R$ 100 e R$ 100 milhões.')
    if not _inteiro(n) or n not in p['prazos']:
        raise ValueError('Prazo fora das opções da modalidade.')
    ref = dados['taxas'][str(p['sgs'])]
    taxa = float(ref['ultima']['valor']) if entrada.get('taxa') is None else entrada['taxa']
    if not _numero(taxa) or not 0 <= taxa <= 20:
        raise ValueError('A taxa mensal deve ficar entre 0% e 20% nesta simulação.')
    div, ess, score, atraso = (entrada.get(k) for k in ('dividas', 'essenciais', 'score', 'atraso'))
    for nome, v in [('Parcelas existentes', div), ('Despesas essenciais', ess)]:
        if v is not None and (not _numero(v) or not 0 <= v <= 1e8):
            raise ValueError(nome + ': informe zero ou um valor positivo.')
    if score is not None and (not _numero(score) or not 0 <= score <= 1000):
        raise ValueError('Score deve estar entre 0 e 1.000.')
    if atraso is not None and (not _inteiro(atraso) or not 0 <= atraso <= 3650):
        raise ValueError('Dias de atraso devem ser inteiros de 0 a 3.650.')
    calc = financiamento(valor, n, taxa, p['sistema'])
    existentes = div if div is not None else 0
    total_mensal = arredondar(calc['maior'] + existentes)
    compromisso = total_mensal / renda
    regras, premissas, pendencias = [], [], []
    status = 'FAVORAVEL'

    def regra(id, nivel, texto):
        nonlocal status
        regras.append({'id': id, 'nivel': nivel, 'texto': texto})
        if nivel == 'RECUSA':
            status = 'NAO_INDICADO'
        elif nivel == 'REVISAO' and status != 'NAO_INDICADO':
            status = 'REVISAO'

    # Capacidade de pagamento: usa a maior parcela, inclusive após ajuste final.
    if total_mensal * 100 > renda * 45 + 1e-7:
        regra('CAPACIDADE', 'RECUSA', 'As prestações consideradas ultrapassam 45% da renda, teto didático de recusa.')
    elif total_mensal * 100 > renda * 30 + 1e-7:
        regra('CAPACIDADE', 'REVISAO', 'O comprometimento fica acima de 30% e até 45%, faixa didática de revisão.')
    else:
        regra('CAPACIDADE', 'OK', 'A prestação considerada fica dentro do limite didático favorável de 30% da renda.')
    if div is None:
        premissas.append('Parcelas existentes não informadas: comprometimento considera somente a nova operação. Não houve consulta a dívidas.')
    if ess is None:
        premissas.append('Despesas essenciais não informadas: renda disponível e suficiência do orçamento não foram verificadas.')
    elif arredondar(renda - total_mensal - ess) < 0:
        regra('ORCAMENTO', 'RECUSA', 'Depois das parcelas e despesas essenciais informadas, o orçamento fica negativo.')
    else:
        regra('ORCAMENTO', 'OK', 'O orçamento informado mantém saldo não negativo após as parcelas e despesas essenciais.')
    if score is None:
        pendencias.append('Histórico e score não consultados; score não foi estimado a partir do salário.')
    elif score < 450:
        regra('SCORE', 'RECUSA', 'Score informado abaixo de 450: recusa pela regra didática do protótipo.')
    elif score < 600:
        regra('SCORE', 'REVISAO', 'Score informado entre 450 e 599: revisão pela regra didática do protótipo.')
    else:
        regra('SCORE', 'OK', 'Score informado atende à faixa didática favorável do protótipo.')
    if atraso is None:
        pendencias.append('Histórico de atrasos não informado e não verificado.')
    elif atraso > 30:
        regra('ATRASO', 'RECUSA', 'Atraso informado acima de 30 dias: recusa pela regra didática do protótipo.')
    elif atraso > 0:
        regra('ATRASO', 'REVISAO', 'Atraso informado entre 1 e 30 dias: revisão pela regra didática do protótipo.')
    else:
        regra('ATRASO', 'OK', 'Atraso zero foi informado para este cenário.')
    if p['id'] == 'consignado':
        pendencias.append('Vínculo, margem consignável, convênio e regras aplicáveis dependem de comprovação. O teto didático não representa margem legal.')
    if p['id'] in ('veiculos', 'imobiliario'):
        pendencias.append('Entrada, avaliação do bem, relação financiamento/garantia e documentação não avaliadas.')
    if p['id'] == 'cartao':
        pendencias.append('Limite disponível, contrato da fatura e eventual oferta sem juros não foram avaliados.')

    # A árvore não concede crédito e só participa no crédito pessoal.
    ratio = valor / (renda * 12)
    modelo = None
    motivo_modelo = 'Modalidade fora do escopo da base P2P de crédito pessoal. Nenhuma probabilidade é produzida para ela.'
    if p['id'] == 'pessoal':
        predicao = prever(ratio, dados['modelo'])
        if predicao['fora_dominio']:
            motivo_modelo = 'Razão pedido/renda fora dos quantis 0,5%–99,5% do treinamento. Inferência suspensa para evitar extrapolação.'
            if entrada.get('usar_modelo') is not False:
                regra('DOMINIO', 'REVISAO', 'Cenário fora do domínio delimitado para o modelo experimental.')
        else:
            modelo = predicao
            motivo_modelo = 'Estimativa de default entre contratos resolvidos da base estrangeira. Não é probabilidade de aprovação bancária.'
            if entrada.get('usar_modelo') is not False:
                if modelo['probabilidade'] > dados['modelo']['limiar_revisao']:
                    regra('MODELO', 'REVISAO', 'A estimativa experimental ultrapassa o limiar de revisão definido no conjunto de calibração.')
                else:
                    regra('MODELO', 'OK', 'A estimativa não ultrapassa o limiar didático de revisão do experimento.')
            else:
                premissas.append('Participação do modelo desativada: o parecer segue apenas as regras, com estimativa exibida como apoio.')

    limite_parcela = max(0, renda * .3 - existentes)
    max_valor = teto_valor(limite_parcela, n, taxa, p['sistema'])
    renda_indicativa = math.ceil(total_mensal / .3 * 100 - 1e-7) / 100
    alternativas = []
    for prazo in p['prazos']:
        try:
            c = financiamento(valor, prazo, taxa, p['sistema'])
            alternativas.append({'prazo': prazo, 'primeira': c['primeira'], 'total': c['total'],
                                 'comprometimento': (c['maior'] + existentes) / renda})
        except ValueError:
            alternativas.append({'prazo': prazo, 'indisponivel': True})
    return {'status': status, 'produto': p['id'], 'nome': p['nome'],
            'entrada': {**entrada, 'prazo': n}, 'taxa': taxa, 'referencia': ref['ultima'], 'sgs': p['sgs'],
            'taxa_personalizada': entrada.get('taxa') is not None, 'calc': calc,
            'comprometimento': compromisso, 'total_mensal': total_mensal, 'modelo': modelo,
            'motivo_modelo': motivo_modelo, 'regras': regras, 'premissas': premissas, 'pendencias': pendencias,
            'renda_livre': None if ess is None else arredondar(renda - total_mensal - ess),
            'limite_parcela': arredondar(limite_parcela), 'valor_indicativo': max_valor,
            'renda_indicativa': renda_indicativa, 'alternativas': alternativas,
            'escopo': 'Pré-análise acadêmica condicionada às premissas; sem concessão real ou chance de aprovação bancária.'}
