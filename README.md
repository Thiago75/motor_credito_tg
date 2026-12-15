# Motor experimental de decisão de crédito

**Gabriel Neri e Thiago Tanaka** — Engenharia da Computação, Faculdade ESEG – Grupo Etapa (2026). Orientador: Marino Catarino.

Este repositório reúne a implementação em Python do motor experimental de decisão de crédito apresentado no Trabalho de Graduação (TG) *Motor experimental de decisão de crédito com regras explicáveis e árvore de decisão*. O projeto integra cálculos financeiros, regras explicáveis e uma árvore de decisão calibrada para realizar simulações acadêmicas de crédito. Inclui a execução pelo terminal em Python, uma interface de demonstração independente em HTML e JavaScript, os parâmetros do modelo, testes automatizados e um script de reprodução do treinamento conforme a metodologia do artigo.

## Executar

### Simulador no navegador

Abra o arquivo [`simulador.html`](simulador.html) diretamente no navegador. Não é necessário instalar Python, dependências ou iniciar um servidor. A página permite escolher as seis modalidades de crédito, reproduzir os quatro cenários fictícios do artigo, personalizar as entradas e comparar o parecer com e sem a participação da árvore de decisão. O modelo e as taxas de referência estão incorporados ao arquivo, permitindo o funcionamento offline.

### Simulador em Python

Python 3.12 recomendado (versão usada no artigo). O simulador utiliza apenas a biblioteca padrão, sem instalação de dependências externas. As bibliotecas do `requirements.txt` são necessárias somente para o treinamento.

```bash
python simular.py
```

Para reproduzir os quatro cenários fictícios de referência:

```bash
python simular.py --cenario base
python simular.py --cenario capacidade
python simular.py --cenario orcamento
python simular.py --cenario modelo
python simular.py --cenario modelo --sem-modelo
```

Exemplo personalizado, com exportação de fluxo, regras, entradas, modelo e referências:

```bash
python simular.py --produto pessoal --renda 5000 --valor 10000 --exportar resultado.json
```

A taxa opcional é expressa em percentual mensal (por exemplo, `--taxa 6.39`). Os campos opcionais não informados permanecem desconhecidos. Use `python simular.py --help` para consultar os argumentos. Utilize apenas dados fictícios; os registros exportados ficam no computador local.

Também é possível importar o núcleo:

```python
from motor_credito import analisar, carregar_dados

dados = carregar_dados()
resultado = analisar({"produto": "pessoal", "renda": 5000, "valor": 10000}, dados)
print(resultado["status"])
print(resultado["calc"]["maior"])
```

## Arquivos

| Arquivo | Função |
|---|---|
| `motor_credito.py` | Validação, cálculo financeiro, regras, inferência e alternativas de prazo. |
| `simular.py` | Interface de terminal, cenários e exportação JSON. |
| `simulador.html` | Interface visual independente, com cálculo financeiro, regras e inferência no navegador. |
| `dados_projeto.json` | Produtos, taxas de referência, árvore de decisão e relatório do experimento. |
| `test_motor.py` | Testes automatizados da implementação Python. |
| `referencia_js.json` | Resultados de referência da demonstração em JavaScript, utilizados nos testes de equivalência. |
| `treinar_modelo.py` | Reprodução do treinamento, seleção, calibração, avaliação e exportação conforme a metodologia do artigo. |
| `requirements.txt` | Dependências do treinamento. |
| `treinamento_resultados/` | Arquivos gerados pelo treinamento, incluindo comparação com o modelo original. |
| `.gitignore` | Exclusão de arquivos locais desnecessários. |
| `README.md` | Documentação de execução e limites. |

## Cálculo financeiro

| Modalidade | SGS | Taxa a.m. | Prazo inicial | Sistema |
|---|---:|---:|---:|---|
| Pessoal | 25464 | 6,39% | 24 | Price |
| Veículos | 25471 | 1,97% | 48 | Price |
| Imobiliário | 25497 | 1,12% | 240 | SAC ilustrativo |
| Consignado | 25469 | 2,14% | 60 | Price |
| Outros bens | 25472 | 6,14% | 24 | Price |
| Cartão parcelado | 25478 | 9,34% | 12 | Price |

Referências BCB/SGS de agosto de 2026, consultadas em 24/10/2026. Os prazos disponíveis seguem os parâmetros definidos para cada modalidade no protótipo. O fluxo é calculado em centavos, com ajuste na última prestação. Para Price, a prestação teórica é `V*i / (1 - (1+i)**(-n))`, ou `V/n` quando a taxa é zero. No SAC, a amortização é constante em centavos, com ajuste final. O comprometimento considera a **maior prestação** e as parcelas existentes informadas, dividido pela renda mensal. Não inclui tributos, tarifas, seguros ou indexadores; não é CET.

## Regras de decisão

| Critério | Favorável | Revisão | Não indicado |
|---|---|---|---|
| Comprometimento | Até 30% | Acima de 30% até 45% | Acima de 45% |
| Score declarado | ≥ 600 | 450 a < 600 | < 450 |
| Atraso declarado | 0 | 1 a 30 dias | Acima de 30 dias |
| Orçamento informado | Saldo ≥ 0 | — | Saldo < 0 |

Uma restrição prevalece sobre revisão. A árvore não pode reverter uma restrição nem aprovar crédito. A estimativa, quando disponível, permanece visível se sua participação for desativada.

## Modelo de árvore de decisão

A árvore `lc-ratio-arvore-2.0.0` utiliza somente `r = valor / (12 * renda)`. A estrutura tem sete nós de divisão e oito folhas (profundidade 3), com conversão da razão para float32 nas comparações. A calibração aplica uma sigmoide ao logit da proporção bruta de default. Os parâmetros completos, incluindo limites e probabilidades, estão em `dados_projeto.json` e não foram arredondados para os valores da tabela do artigo.

O domínio inclusivo é `[0.01889313210848644, 0.5208333333333334]`; fora dele não se exibe probabilidade. O limiar de revisão é `0.28697318043232595`, com comparação estritamente superior. A folha 13 coincide com esse limiar; a folha 14 o ultrapassa. O modelo só participa no crédito pessoal não consignado. Nas demais modalidades, não há inferência.

O relatório original registra treinamento 2007–2012, seleção 2013, calibração 2014 e teste 2015. A AUC de teste de 0,5997 e as demais métricas foram preservadas no JSON como resultados históricos do experimento. O script de treinamento gera resultados independentes para comparação.

## Reproduzir o treinamento

O artigo registra Python 3.12, pandas e scikit-learn 1.8.0. O `requirements.txt` sem versões fixas permite instalar versões compatíveis com o ambiente, mas não garante resultados idênticos em versões futuras. Para registrar o ambiente efetivamente utilizado, consulte o campo `ambiente` do relatório gerado e, se necessário, execute `python -m pip freeze`.

```bash
python -m pip install -r requirements.txt
python treinar_modelo.py
```

O script baixa automaticamente a base pública [Lending Club loan dataset for granting models](https://doi.org/10.5281/zenodo.11295916) (CC BY 4.0), verifica seu SHA-256 e utiliza o arquivo `dados/LC_loans_granting_model_dataset.csv`. Também é possível indicar um CSV original já baixado:

```bash
python treinar_modelo.py --csv caminho/LC_loans_granting_model_dataset.csv
```

A base original contém 1.347.681 contratos. O experimento utiliza 829.347 contratos, com renda e valor positivos, identificadores únicos, datas válidas e rótulos binários. O alvo é `default` (0 = Fully Paid; 1 = Charged Off). A única variável preditora é `loan_amnt / revenue`.

| Partição | Ano de concessão | Contratos | Default |
|---|---|---:|---:|
| Treinamento | 2007–2012 | 95.898 | 15.075 |
| Seleção | 2013 | 134.804 | 21.024 |
| Calibração | 2014 | 223.102 | 41.161 |
| Teste reservado | 2015 | 375.543 | 75.802 |

O treinamento compara árvores com profundidades máximas 2 e 3, critério `log_loss`, semente 42, mínimo por folha de 2% do treinamento (piso de 500; 1.918 registros neste experimento) e restrição monotônica crescente. A escolha utiliza o menor log loss de 2013. As regressões logísticas são comparações auxiliares, não integrantes do simulador. A calibração ajusta uma sigmoide sobre o logit das probabilidades brutas usando 2014; o percentil 90 define o limiar didático de revisão. O domínio é delimitado pelos quantis de 0,5% e 99,5% do treinamento. O teste de 2015 permanece reservado para avaliação final, com referência constante baseada na prevalência de default de 2014.

### Resultados do treinamento

O treinamento executado com a base pública reproduziu as métricas reportadas no artigo, na precisão publicada:

| Métrica de teste | Artigo | Nova execução |
|---|---:|---:|
| AUC ROC | 0,5997 | 0,5997 |
| Average precision | 0,2547 | 0,2547 |
| Brier | 0,1583 | 0,1583 |
| Log loss | 0,4944 | 0,4944 |
| KS | 0,1527 | 0,1527 |

O script gera os seguintes arquivos em `treinamento_resultados/` (ou no diretório indicado por `--saida`):

- `arvore_decisao.json`: estrutura, probabilidades, calibração, domínio e limiar do novo treinamento.
- `relatorio_treinamento.json`: ambiente, partições, parâmetros, métricas e avaliação.
- `comparacao_original.json`: comparação de estrutura, probabilidades e diferenças numéricas com `dados_projeto.json`, quando este está presente.

A correspondência das métricas arredondadas não implica identidade de todos os parâmetros; consulte a comparação completa. O script não sobrescreve `dados_projeto.json`. O CSV bruto não precisa ser versionado: a fonte e o download são documentados. Os questionários e a base exploratória inicial não participaram do treinamento V2.

## Testes automatizados

```bash
python -m unittest -v
```

Os testes da implementação em Python conferem 85 entradas do simulador (incluindo entradas inválidas e opções das seis modalidades) e 2.038 razões de inferência, utilizando como referência os resultados da demonstração em JavaScript. Também verificam os quatro cenários do artigo, monotonicidade, amortização e a comparação estrita do limiar. Valores monetários, folhas e encaminhamentos são comparados exatamente; outros números reais admitem tolerância de ponto flutuante.

| Cenário | Maior parcela | Comprometimento | Parecer |
|---|---:|---:|---|
| Inicial | R$ 825,89 | 16,52% | Favorável no cenário |
| Parcela excessiva | R$ 3.715,80 | 74,32% | Não indicado |
| Orçamento negativo | R$ 412,87 | 13,76% | Não indicado |
| Revisão do modelo | R$ 564,94 | 28,25% | Precisa de revisão |

## Escopo e limitações

O repositório disponibiliza o motor de simulação em Python com interface de terminal e uma página HTML independente para demonstração no navegador, com os artefatos do modelo incorporados em JSON. A página contém somente o simulador, sem os slides da apresentação. O CSV bruto da Lending Club não é distribuído no repositório; o script obtém a fonte pública automaticamente. O script `treinar_modelo.py` permite reproduzir a metodologia documentada no artigo. As métricas foram reproduzidas na precisão publicada. O arquivo `treinamento_resultados/comparacao_original.json` registra a equivalência da estrutura e das probabilidades brutas, além da igualdade dos limites do domínio. A AUC, a average precision e o KS coincidem nos valores completos registrados; Brier, log loss, calibração e limiar apresentam pequenas diferenças numéricas. O modelo original permanece preservado em `dados_projeto.json`. A atualização online opcional das taxas mencionada no artigo não está implementada nas interfaces disponibilizadas; são utilizadas as taxas de referência do experimento, com personalização por cenário. A exportação do resultado em JSON está disponível pela interface de terminal. Os testes de equivalência não constituem validação bancária.

Pré-análise estritamente acadêmica, sem consulta a birôs, contratação ou probabilidade validada para a população brasileira. Os limites são didáticos, e a estimativa de default não representa chance de aprovação. Não utilize para decisões reais de crédito.

## Fontes

- Neri, Gabriel; Tanaka, Thiago. *Motor experimental de decisão de crédito com regras explicáveis e árvore de decisão*. ESEG, 2026.
- Ariza-Garzón, Sanz-Guerrero, Arroyo Gallardo e Lending Club. *Lending Club loan dataset for granting models* (2024). CC BY 4.0. DOI: [10.5281/zenodo.11295916](https://doi.org/10.5281/zenodo.11295916).
- Banco Central do Brasil (BCB). Sistema Gerenciador de Séries Temporais (SGS): séries 25464, 25469, 25471, 25472, 25478 e 25497.
