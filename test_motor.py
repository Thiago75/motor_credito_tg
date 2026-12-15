"""Testes automatizados do motor experimental de crédito."""
import json
import math
import unittest
from pathlib import Path
from motor_credito import analisar, carregar_dados, financiamento, prever
from simular import CASOS

DADOS = carregar_dados()
REF = json.loads(Path(__file__).with_name('referencia_js.json').read_text(encoding='utf-8'))


class TestMotor(unittest.TestCase):
    def comparar(self, atual, esperado):
        # Tolerância apenas para resultados reais IEEE-754; textos, folhas,
        # encaminhamentos e valores monetários devem coincidir.
        if isinstance(esperado, dict):
            self.assertEqual(atual.keys(), esperado.keys())
            for k in esperado:
                self.comparar(atual[k], esperado[k])
        elif isinstance(esperado, list):
            self.assertEqual(len(atual), len(esperado))
            for a, e in zip(atual, esperado):
                self.comparar(a, e)
        elif isinstance(esperado, float) and abs(esperado - round(esperado, 2)) > 1e-12:
            self.assertTrue(math.isclose(atual, esperado, rel_tol=1e-14, abs_tol=1e-15), (atual, esperado))
        else:
            self.assertEqual(atual, esperado)

    def test_equivalencia_cenarios_js(self):
        for c in REF['casos']:
            with self.subTest(entrada=c['entrada']):
                if 'erro' in c:
                    with self.assertRaises(ValueError) as ctx:
                        analisar(c['entrada'], DADOS)
                    self.assertEqual(str(ctx.exception), c['erro'])
                else:
                    self.comparar(analisar(c['entrada'], DADOS), c['resultado'])

    def test_equivalencia_inferencia_js(self):
        for esperado in REF['inferencia']:
            with self.subTest(ratio=esperado['ratio']):
                self.comparar(prever(esperado['ratio'], DADOS['modelo']), esperado)

    def test_monotonicidade(self):
        ps = [prever(c['ratio'], DADOS['modelo'])['probabilidade'] for c in sorted(REF['inferencia'], key=lambda c: c['ratio'])]
        self.assertTrue(all(a <= b for a, b in zip(ps, ps[1:])))

    def test_tabela_8(self):
        for nome, status, maior in [('base','FAVORAVEL',825.89),('capacidade','NAO_INDICADO',3715.80),
                                     ('orcamento','NAO_INDICADO',412.87),('modelo','REVISAO',564.94)]:
            with self.subTest(cenario=nome):
                r = analisar(CASOS[nome], DADOS)
                self.assertEqual(r['status'], status)
                self.assertEqual(r['calc']['maior'], maior)
        r = analisar(CASOS['base'], DADOS)
        self.assertEqual(r['calc']['primeira'], 825.73)
        self.assertEqual(r['calc']['total'], 19817.68)
        self.assertEqual(r['calc']['juros'], 9817.68)
        self.assertEqual(r['modelo']['folha'], 4)
        self.assertAlmostEqual(r['modelo']['probabilidade'], .14387378691557676, places=14)

    def test_limiar_estrito(self):
        r = analisar({'produto':'pessoal','renda':5000,'valor':24000,'taxa':0}, DADOS)
        self.assertEqual(r['modelo']['folha'], 13)
        self.assertEqual(r['modelo']['probabilidade'], DADOS['modelo']['limiar_revisao'])
        self.assertEqual(r['status'], 'FAVORAVEL')
        self.assertEqual(analisar({**CASOS['modelo'],'usar_modelo':False}, DADOS)['status'], 'FAVORAVEL')

    def test_fluxos(self):
        for sistema in ('PRICE','SAC'):
            for taxa in (0,1.12,6.39):
                c = financiamento(10000,24,taxa,sistema)
                self.assertEqual(c['fluxo'][-1]['saldo'],0)
                self.assertEqual(sum(round(x['amortizacao']*100) for x in c['fluxo']),1000000)
                self.assertEqual(round((c['juros']+10000)*100),round(c['total']*100))


if __name__ == '__main__':
    unittest.main()
