"""Interface de terminal para o motor experimental de crédito."""
import argparse
import json
from pathlib import Path

from motor_credito import analisar, carregar_dados

CASOS = {
    'base': {'produto': 'pessoal', 'renda': 5000, 'valor': 10000},
    'capacidade': {'produto': 'pessoal', 'renda': 5000, 'valor': 45000},
    'orcamento': {'produto': 'pessoal', 'renda': 3000, 'valor': 5000, 'essenciais': 2700},
    'modelo': {'produto': 'pessoal', 'renda': 2000, 'valor': 12000, 'taxa': 1},
}
ROTULOS = {'FAVORAVEL': 'Favorável no cenário', 'REVISAO': 'Precisa de revisão',
           'NAO_INDICADO': 'Não indicado neste cenário'}


def dinheiro(v):
    return 'R$ ' + f'{v:,.2f}'.replace(',', '_').replace('.', ',').replace('_', '.')


def percentual(v):
    return f'{v * 100:.2f}%'.replace('.', ',')


def mostrar(r):
    c = r['calc']
    print('\n' + ROTULOS[r['status']].upper())
    print(r['nome'], '|', r['entrada']['prazo'], 'meses |', c['sistema'])
    origem = 'personalizada' if r['taxa_personalizada'] else f"BCB/SGS {r['sgs']} — {r['referencia']['data']}"
    print(f"Taxa mensal: {percentual(r['taxa'] / 100)} ({origem})")
    for nome, campo in [('Primeira parcela', 'primeira'), ('Última parcela', 'ultima'),
                        ('Maior parcela', 'maior'), ('Total pago', 'total'), ('Total de juros', 'juros')]:
        print(f'{nome}: {dinheiro(c[campo])}')
    print('Comprometimento:', percentual(r['comprometimento']))
    print('Saldo após parcelas e despesas:', 'Não verificado' if r['renda_livre'] is None else dinheiro(r['renda_livre']))
    print('\nREGRAS')
    for regra in r['regras']:
        print(f"[{regra['nivel']}] {regra['id']}: {regra['texto']}")
    print('\nMODELO EXPERIMENTAL')
    print(r['motivo_modelo'])
    if r['modelo']:
        m = r['modelo']
        print(f"Razão: {m['ratio']:.8f} | Folha: {m['folha']} | Contratos no treino: {m['n_treino']}")
        print('Default bruto:', percentual(m['bruta']), '| Calibrado:', percentual(m['probabilidade']))
        for passo in m['caminho']:
            print(f"  Nó {passo['no']}: r {passo['operador']} {passo['limite']:.8f}")
    print('\nPREMISSAS E PENDÊNCIAS')
    for texto in r['premissas'] + r['pendencias']:
        print('-', texto)
    print('\nALTERNATIVAS DE PRAZO (mesma taxa)')
    for a in r['alternativas']:
        if a.get('indisponivel'):
            print(f"{a['prazo']:3} meses | indisponível")
        else:
            print(f"{a['prazo']:3} meses | primeira {dinheiro(a['primeira'])} | total {dinheiro(a['total'])} | renda {percentual(a['comprometimento'])}")
    print('Parcela indicativa (regra de 30%):', dinheiro(r['limite_parcela']))
    print('Valor indicativo (não é limite aprovado):', dinheiro(r['valor_indicativo']))
    print('Renda indicativa (regra de 30%):', dinheiro(r['renda_indicativa']))
    print('\n' + r['escopo'])
    print('Não inclui tributos, tarifas, seguros ou indexadores; não é CET.')


def numero(texto, inteiro=False):
    texto = texto.strip().replace(',', '.')
    if not texto:
        return None
    return int(texto) if inteiro else float(texto)


def interativo(dados):
    print('MOTOR EXPERIMENTAL DE CRÉDITO — use apenas dados fictícios')
    for p in dados['produtos']:
        print(f"  {p['id']}: {p['nome']} ({dados['taxas'][str(p['sgs'])]['ultima']['valor']}% a.m.)")
    produto = input('Modalidade [pessoal]: ').strip() or 'pessoal'
    p = next((p for p in dados['produtos'] if p['id'] == produto), None)
    if p is None:
        raise ValueError('Modalidade inválida.')
    e = {'produto': produto, 'renda': numero(input('Salário mensal (R$): ')),
         'valor': numero(input('Valor solicitado (R$): '))}
    print('Campos opcionais: Enter = desconhecido ou padrão da modalidade.')
    e['prazo'] = numero(input(f"Prazo {p['prazos']} [padrão {p['prazo']}]: "), True)
    for k, label in [('taxa', 'Taxa personalizada (% a.m.)'), ('dividas', 'Parcelas existentes (R$)'),
                     ('essenciais', 'Despesas essenciais (R$)'), ('score', 'Score declarado'), ('atraso', 'Dias de atraso')]:
        e[k] = numero(input(label + ': '), k == 'atraso')
    e['usar_modelo'] = input('Ativar participação da árvore? [S/n]: ').strip().lower() != 'n'
    return e


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cenario', choices=CASOS, help='Cenários fictícios da Tabela 8')
    parser.add_argument('--produto', choices=['pessoal', 'veiculos', 'imobiliario', 'consignado', 'outros', 'cartao'])
    parser.add_argument('--renda', type=float)
    parser.add_argument('--valor', type=float)
    parser.add_argument('--prazo', type=int)
    parser.add_argument('--taxa', type=float, help='Percentual ao mês (ex.: 6.39)')
    parser.add_argument('--dividas', type=float)
    parser.add_argument('--essenciais', type=float)
    parser.add_argument('--score', type=float)
    parser.add_argument('--atraso', type=int)
    parser.add_argument('--sem-modelo', action='store_true', help='Retira a influência da árvore do parecer')
    parser.add_argument('--exportar', type=Path, help='Salva resultado completo em JSON local')
    args = parser.parse_args()
    dados = carregar_dados()
    try:
        campos = ('produto', 'renda', 'valor', 'prazo', 'taxa', 'dividas', 'essenciais', 'score', 'atraso')
        ajustes = {k: getattr(args, k) for k in campos if getattr(args, k) is not None}
        if args.cenario:
            entrada = {**CASOS[args.cenario], **ajustes}
        elif ajustes:
            entrada = {'produto': 'pessoal', **ajustes}
        else:
            entrada = interativo(dados)
        if args.sem_modelo:
            entrada['usar_modelo'] = False
        resultado = analisar(entrada, dados)
        mostrar(resultado)
        if args.exportar:
            pacote = {'versao_modelo': 'lc-ratio-arvore-2.0.0', 'resultado': resultado,
                      'referencia_taxa': dados['taxas'][str(resultado['sgs'])],
                      'fonte_modelo': dados['relatorio']['fonte']}
            args.exportar.write_text(json.dumps(pacote, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
            print('Registro exportado:', args.exportar)
    except (ValueError, OSError, EOFError, KeyboardInterrupt) as e:
        parser.exit(1, f'\nCenário não calculado: {e}\n')


if __name__ == '__main__':
    main()
