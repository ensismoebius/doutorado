"""What each step and each experiment of the grid tab is, in plain Portuguese.

The window shows these texts under the list of commands when a step or an experiment is clicked, and
`run.sh jobs guide <experiment>` prints them. They say what a thing is and does, which does not
change; where it is now, and what to do about it, is said by workflow.py.

Write for someone who knows neither the grid nor the experiment: a question, what is done, what comes
out. A technical word is explained where it first appears. Sizes are counted from the tasks, never
typed. An experiment that has no entry in EXPERIMENTS yet is explained from its own files: a phase from
what its profiles declare, a job script from its header. Only the question it answers is then missing.
"""
from __future__ import annotations

import json

import campaigns
from catalogue import NN

FOLD = ("As pessoas são divididas em 5 grupos. A cada vez, um grupo fica de fora para o teste e os outros 4 servem para o treino. "
        "Cada uma dessas 5 vezes é uma dobra.")
WORLD = ("WORLD é o programa que desmonta a voz gravada, altera uma parte dela e monta de novo. Ele imita quatro problemas: voz áspera, "
         "voz trêmula, saltos de tom e falhas em que a voz some.")
FIXED = "Todas as dobras usam a mesma configuração, a vencedora da \"Seleção de características\"."
INSIDE = "Em cada dobra, a forma de extrair as características e a configuração da rede são escolhidas só com as pessoas do treino."

# {step: ((heading, text), ...)}
STEPS = {
    "install": (
        ("O que é", "Colocar no grid o programa que faz os experimentos."),
        ("O que faz", "Copia o código desta máquina para o grid, compila lá e roda um teste rápido para ver se funciona."),
        ("Quando fazer", "Na primeira vez, e de novo quando o código C++ ou as configurações dos experimentos mudarem."),
        ("Quanto demora", "De 10 a 30 minutos. Esta máquina precisa ficar ligada até o fim."),
    ),
    "prepare": (
        ("O que é", "Um cálculo feito antes, que este experimento aproveita."),
        ("O que faz", "Outro experimento calcula e guarda os dados que este vai usar. Assim, as tarefas não precisam repetir o mesmo cálculo."),
        ("Se faltar", "As tarefas param logo no começo e avisam o que falta."),
    ),
    "trial": (
        ("O que é", "Um teste com poucas tarefas, uma de cada tipo."),
        ("O que faz", "Roda essas tarefas de verdade, até o fim. Se houver um erro, você descobre antes de enviar todas as outras."),
        ("O que sai", "Os resultados deste teste já valem. Essas tarefas não são repetidas na etapa Enviar."),
    ),
    "send": (
        ("O que é", "Entregar ao grid a lista de tarefas do experimento."),
        ("O que faz", "Um programa que fica no servidor do grid pede uma vaga para cada tarefa. Quando o grid está cheio, ele espera e tenta de novo."),
        ("Este computador", "Você pode desligar depois do envio, porque o programa continua trabalhando no servidor do grid."),
    ),
    "run": (
        ("O que é", "É quando o grid faz as contas."),
        ("O que faz", "Cada tarefa aceita entra na fila e começa quando um processador fica livre. Várias rodam ao mesmo tempo."),
        ("Este computador", "Você pode deixar este computador desligado, porque os resultados ficam guardados no grid."),
        ("Se passar do tempo", "O próprio grid confere as tarefas a cada 10 minutos. Se uma tarefa parar por falta de tempo, o grid envia essa tarefa "
                               "mais uma vez, para uma fila que aceita vários dias. Nos experimentos com escolha em cada dobra, a tarefa continua da dobra em que parou."),
        ("Se uma falhar", "As outras tarefas continuam. Depois, você pode enviar de novo só a que falhou."),
    ),
    "fetch": (
        ("O que é", "Copiar os resultados do grid para esta máquina."),
        ("O que faz", "Traz os arquivos das tarefas que terminaram. Nada é apagado no grid."),
        ("Proteção", "Se a pasta deste computador já tiver resultados antigos, a janela pergunta antes e guarda os antigos em outra pasta."),
    ),
    "tables": (
        ("O que é", "Transformar os resultados nas tabelas e nos números do texto."),
        ("O que faz", "Roda os comandos que leem os resultados, fazem os testes estatísticos, escrevem as tabelas e compilam o PDF."),
        ("Proteção", "Nenhum número do texto é digitado à mão: todos saem destes comandos. Se um resultado estiver errado ou faltando, o comando para e mostra qual foi."),
    ),
}

# {campaign: ((heading, text), ...)}
EXPERIMENTS = {
    "warmdegraded": (
        ("O que é", "Uma preparação, e não um experimento: ela não responde a nenhuma pergunta."),
        ("O que faz", "Altera todas as gravações de voz das duas bases, uma vez para cada tipo e grau de disfonia simulada, e guarda no grid."),
        ("Para que serve", "Os experimentos da disfonia só leem estas vozes. Antes, cada tarefa refazia as mesmas alterações, e isso tomava quase todo o tempo dela."),
        ("Quando refazer", "Depois de cada instalação do programa."),
    ),
    "warm": (
        ("O que é", "Uma preparação, e não um experimento: ela não responde a nenhuma pergunta."),
        ("O que faz", "Calcula uma vez as características da voz e do EEG, isto é, os números que descrevem cada gravação, e guarda no grid."),
        ("Para que serve", "Todos os outros experimentos deste mapa leem essas características. Sem isso, cada tarefa repetiria horas da mesma conta."),
        ("Quando refazer", "Depois de cada instalação do programa."),
    ),
    "pfneuron": (
        ("Pergunta", "Existe uma configuração melhor para as redes que reconhecem a pessoa?"),
        ("O que faz", "Parte da configuração atual e muda uma coisa por vez. Na rede de pulsos: como o neurônio volta depois de disparar, a "
                      "curva usada no treino e o número de passos de tempo. Na rede sem pulsos: a função de ativação. Também compara de qual "
                      "camada da rede sai a resposta."),
        ("Como escolhe", "Em cada dobra, a escolha usa só as pessoas do treino. " + FOLD),
        ("Para que serve", "Se outra configuração for melhor, a autenticação e a disfonia simulada são refeitas com ela."),
    ),
    "p00neuron": (
        ("Pergunta", "As mesmas mudanças no neurônio melhoram o SNN-AE?"),
        ("O que é o SNN-AE", "Uma rede de pulsos que aprende a montar o vetor de características da gravação. Ela não reconhece a pessoa."),
        ("O que faz", "Treina o SNN-AE com cada mudança, para a voz e para o EEG, e calcula a pontuação da engenharia paraconsistente de características."),
        ("Para que serve", "Eles entram na mesma classificação dos outros extratores. A escolha também é feita dentro de cada dobra, no experimento "
                           "\"Escolha dos autoencoders\"."),
    ),
    "p00depth": (
        ("Pergunta", "Um autoencoder com mais camadas monta um vetor de características melhor, na base inteira?"),
        ("O que faz", "Treina os autoencoders da seleção de características com 3 a 6 camadas no codificador, em vez de 2, para a voz e para o EEG, e "
                      "calcula a pontuação da engenharia paraconsistente de características de cada um."),
        ("Para que serve", "Eles entram na mesma classificação dos outros extratores. Se um deles for o melhor autoencoder de um sinal, é ele que vai "
                           "para a comparação entre tipos de extrator."),
    ),
    "pfae": (
        ("Pergunta", "Em cada dobra, algum dos novos autoencoders monta um vetor de características melhor do que o usado hoje?"),
        ("O que faz", "Treina 81 autoencoders em cada dobra, só com as pessoas do treino, e calcula a pontuação da engenharia paraconsistente de "
                      "características de cada um. São os 12 de hoje, 33 com outros neurônios e 36 com mais camadas: de 3 a 6 no codificador, em vez de 2."),
        ("Se uma nova vencer", "Na dobra em que o novo autoencoder venceu, a autenticação é treinada e testada de novo com o vetor de características dele."),
        ("Se nenhuma vencer", "O vetor continua o mesmo, e nada roda de novo."),
    ),
    "perfold": (
        ("Pergunta", "Dá para confirmar quem é a pessoa pela voz, pelo EEG ou pelos dois juntos?"),
        ("O que faz", "Usa a base de Coretto, com 15 pessoas, e mede o erro sempre com pessoas que a rede não viu no treino. Compara a rede "
                      "de pulsos, a mesma rede sem pulsos e uma conta simples, sem rede. Inclui ainda um teste com a voz misturada a um sussurro artificial."),
        ("Como escolhe", INSIDE + " " + FOLD),
        ("Para que serve", "É o resultado principal da tese."),
    ),
    "pfbiomex": (
        ("Pergunta", "O resultado principal se repete com outras pessoas?"),
        ("O que faz", "Aplica o mesmo método, sem mudar nada, à BIOMEX-DB, uma base com 45 pessoas. Nela só há fala em voz alta, sem fala imaginada."),
        ("Como escolhe", INSIDE),
        ("Para que serve", "Para ver se as conclusões tiradas da base de Coretto continuam valendo."),
    ),
    "pfskip": (
        ("Pergunta", "As conexões residuais diminuem o erro das redes? E uma rede com mais blocos erra menos?"),
        ("O que é a conexão residual", "Uma soma: a entrada de cada bloco da rede é somada à saída dele. Ela foi criada para redes com dezenas de camadas."),
        ("O que faz", "Treina a mesma rede com e sem as conexões residuais, com 1, 2, 4 e 8 blocos, e também sem nenhum bloco. Usa a rede de pulsos e a rede sem pulsos, "
                      "com a voz e o EEG separados, nas duas bases. Cada dobra usa o extrator que já escolheu, clássico ou autoencoder."),
        ("Como escolhe", "O erro medido nas pessoas de teste mostra se as conexões residuais ajudam. A escolha de cada dobra usa só as pessoas de treino."),
        ("Limite", "A normalização tdBN fica desligada, como no resto da tese. O resultado vale para redes sem ela."),
    ),
    "pftdbn": (
        ("Pergunta", "A normalização tdBN ajuda a rede de pulsos?"),
        ("O que é a tdBN", "Um ajuste que mantém os valores que chegam aos neurônios numa faixa em que eles conseguem disparar."),
        ("O que faz", "Treina a rede com a tdBN, nas duas bases. O lado sem a tdBN já foi treinado na escolha das redes e não roda de novo."),
        ("Resposta", "Nenhum efeito foi detectado."),
    ),
    "pflvl4": (
        ("Pergunta", "O nível da wavelet que separa melhor as pessoas no EEG também diminui o erro do reconhecimento?"),
        ("O que é o nível", "Quantas vezes o sinal é dividido em faixas de frequência. O EEG usa o nível 2 na fala em voz alta e o 3 na imaginada; a voz usa o 4."),
        ("O que faz", "Repete o reconhecimento pelo EEG com o nível 4, nas duas bases, com a rede de pulsos, a rede sem pulsos e a conta simples."),
        ("Comparação", "Os resultados com o nível escolhido já foram calculados na escolha das redes e na autenticação principal. Este experimento muda só o nível."),
    ),
    "pfext": (
        ("Pergunta", "A família do extrator escolhido para a voz limpa deixa o sistema mais frágil ao sussurro cheio?"),
        ("O que faz", "Testa as três famílias de extratores (manual, autoencoder e PCA) na voz com estímulos vistos, nas duas bases, com a DSNN na configuração inicial e o sussurro cheio nos dois cenários."),
        ("Como aproveita o que já existe", "Na base de Coretto, os 9 treinos limpos já existem. Na BIOMEX-DB, o autoencoder limpo já existe. Só os 6 treinos limpos (manual e PCA) da BIOMEX-DB precisam rodar; depois, 36 tarefas só pontuam os modelos com o sussurro."),
        ("Regra", "Compara o aumento do EER causado pelo sussurro (autoencoder menos manual, e PCA menos manual) nas 15 dobras de cada base, com correção de Holm nas 8 comparações."),
    ),
    "pfworld": (
        ("Pergunta", "O reconhecimento continua funcionando se a voz da pessoa mudar por um problema vocal?"),
        ("O que faz", "Treina com a voz normal e testa com a voz alterada, em vários graus, na base de Coretto. " + WORLD),
        ("Comparação", "Cada grau é comparado com a voz que passou pelo programa sem alteração, porque só passar por ele já muda um pouco a voz."),
        ("Como escolhe", INSIDE),
    ),
    "pfbxworld": (
        ("Pergunta", "O efeito da voz alterada é o mesmo com outras pessoas?"),
        ("O que faz", "Repete na BIOMEX-DB, com 45 pessoas, o experimento de disfonia simulada da base de Coretto. " + WORLD),
        ("Como escolhe", INSIDE),
        ("Para que serve", "Um efeito que aparece nas duas bases é mais confiável do que um que aparece só em uma."),
    ),
    "phase00": (
        ("Pergunta", "Qual vetor de características separa melhor uma pessoa da outra?"),
        ("O que faz", "Compara três formas de montar o vetor de características: contas clássicas sobre as frequências, redes que aprendem a montá-lo (com e sem pulsos) e PCA, "
                      "uma redução matemática. Faz isso para a voz, para o EEG da fala em voz alta e para o EEG da fala imaginada."),
        ("Como compara", "Usa a pontuação da lógica paraconsistente. Ela mede o quanto as gravações de cada pessoa se parecem entre si e diferem das gravações das outras. "
                         "Nenhuma rede de reconhecimento é treinada."),
        ("Para que serve", "A forma vencedora vai para os outros experimentos deste mapa."),
    ),
    "phase01": (
        ("Pergunta", "Dá para confirmar quem é a pessoa pela voz, pelo EEG ou pelos dois, com uma configuração só?"),
        ("O que faz", "Mede o erro na base de Coretto, com 15 pessoas, sempre com pessoas que a rede não viu no treino. " + FIXED),
        ("Para que serve", "Para comparar com o resultado principal, em que cada dobra escolhe a própria configuração."),
    ),
    "biomex": (
        ("Pergunta", "Com a configuração fixa, o resultado se repete com outras pessoas?"),
        ("O que faz", "Repete a autenticação na BIOMEX-DB, com 45 pessoas. Nada é escolhido nesta base: a configuração vem da base de Coretto."),
        ("Para que serve", "Para ver se as conclusões tiradas da base de Coretto continuam valendo."),
    ),
    "world": (
        ("Pergunta", "Com a configuração fixa, o reconhecimento continua funcionando se a voz mudar por um problema vocal?"),
        ("O que faz", "Treina com a voz normal e testa com a voz alterada, em vários graus, na base de Coretto. " + WORLD),
        ("Para que serve", "Para comparar com o mesmo experimento feito com escolha em cada dobra."),
    ),
    "bxworld": (
        ("Pergunta", "Com a configuração fixa, o efeito da voz alterada é o mesmo com outras pessoas?"),
        ("O que faz", "Repete na BIOMEX-DB, com 45 pessoas, o experimento de disfonia simulada da base de Coretto. " + WORLD),
        ("Para que serve", "Para ver se um efeito encontrado em uma base aparece também na outra."),
    ),
    "p00lvl": (
        ("Pergunta", "Em quantas faixas de frequência vale a pena dividir o sinal?"),
        ("O que é o nível", "A DTWPT divide o sinal em faixas de frequência. O nível diz quantas vezes ela divide: cada nível a mais dobra o número de faixas."),
        ("O que faz", "Repete as contas clássicas da \"Seleção de características\" em quatro níveis, para a voz e para o EEG, e compara as pontuações."),
        ("Resposta", "O melhor nível da voz não é o do EEG. Para o EEG faltou testar níveis menores, o que virou o experimento \"Nível da DTWPT: EEG\"."),
    ),
    "p00lvle": (
        ("Pergunta", "Para o EEG, um nível ainda menor da DTWPT é melhor?"),
        ("O que é o nível", "Quantas vezes o sinal é dividido em faixas de frequência: cada nível a mais dobra o número de faixas."),
        ("O que faz", "Repete o teste só com o EEG, nos três níveis mais baixos."),
        ("Resposta", "O EEG da fala em voz alta e o da fala imaginada ficaram cada um com o seu nível, usado em toda a tese."),
    ),
    "p00frm": (
        ("Pergunta", "É melhor ler a gravação inteira de uma vez ou em pedaços curtos?"),
        ("O que são os quadros", "São pedaços curtos, de alguns centésimos de segundo. É assim que os sistemas de voz costumam trabalhar."),
        ("O que faz", "Calcula as características da voz de três jeitos: a gravação inteira, em quadros, e em quadros com a variação de um para o outro."),
        ("Resposta", "A melhor pontuação foi a da gravação inteira. Por isso, os experimentos da tese usam a gravação inteira."),
    ),
    "loso": (
        ("Pergunta", "Uma rede de pulsos reconstrói um sinal tão bem quanto a mesma rede sem pulsos?"),
        ("O que faz", "Cada rede reduz um trecho do sinal a poucos números e tenta reconstruí-lo. O erro é a diferença entre o original e o reconstruído. "
                      "Usa duas bases de voz e duas de EEG."),
        ("Como testa", "Sempre com pessoas que ficaram fora do treino, em 6 divisões por base."),
        ("Resposta", "A rede de pulsos errou mais do que a rede sem pulsos nas quatro bases."),
    ),
    "window": (
        ("Pergunta", "Qual é o melhor tamanho do trecho de sinal para o estudo preliminar?"),
        ("O que é a janela", "O trecho que a rede lê de cada vez. No estudo preliminar ele tem 256 amostras."),
        ("O que faz", "Repete a comparação principal com trechos de 64, 128 e 512 amostras, nas duas bases de voz e nas duas de EEG. O trecho de 1024 amostras, "
                      "o mais demorado, foi testado em uma base de voz e uma de EEG."),
        ("Como é dividido", "Cada tarefa treina uma dobra inteira, com todas as repetições. Com 1024 amostras isso passaria de um dia; por isso, cada repetição é uma "
                            "tarefa, e a última a terminar junta os resultados da dobra. O resultado é o mesmo: as repetições não dependem umas das outras."),
        ("Como escolhe", "Em cada dobra, fica o tamanho com o menor erro médio das duas redes, medido em pessoas que não estão nem no treino nem no teste."),
        ("Se outro tamanho vencer", "Naquela dobra, as tabelas passam a usar o resultado que este teste já calculou com o tamanho vencedor. A comparação principal, com 256 "
                                    "amostras, não roda de novo. A pré-validação e os estudos de apoio do artigo, que só rodaram com 256, precisam rodar de "
                                    "novo, e só depois disso as tabelas e os números do texto podem ser refeitos. Os experimentos da tese não mudam, porque usam "
                                    "a gravação inteira."),
    ),
    "windowval": (
        ("Pergunta", "Qual é o erro de validação de cada tamanho de janela, sem olhar o teste?"),
        ("O que faz", "Treina de novo as duas redes que cada dobra escolheu, o SNN-AE e a mesma rede sem pulsos (ANN-AE), só com as pessoas de treino, "
                      "e mede o erro de validação em pessoas que não estão nem no treino nem no teste."),
        ("Para que serve", "Os números deste experimento servem para escolher o tamanho da janela em cada dobra. A escolha não usa o erro de teste."),
    ),
    "00_meeting01_prevalidate_gridunesp": (
        ("Pergunta", "Vale a pena incluir no estudo preliminar as redes que leem o sinal em sequência (LSTM, GRU e Transformer)?"),
        ("O que faz", "Treina uma versão reduzida de cada uma e mede o erro e o tempo de treino. Roda tudo num trabalho só, na mesma máquina, para "
                      "os tempos poderem ser comparados."),
        ("Resposta", "Elas ficaram fora da comparação principal; este teste guarda o motivo, com números."),
    ),
}

# The signs of the boxes, for a window too low to show them under the map.
TABS = {  # what each tab of the window is for
    "guide": (("O que é", "O caminho completo da tese, um passo de cada vez: do computador sem nada instalado até o PDF pronto."),
              ("Como usar", "Escolha um passo na lista e siga a página dele. O botão \"Rodar este passo\" faz o trabalho, e a página mostra o que saiu.")),
    "run": (("O que é", "A lista de todos os comandos da tese e a saída do comando que está rodando."),
            ("Como usar", "Clique em um comando para ler aqui o que ele faz. Os valores dele aparecem ao lado da lista, com o botão Rodar. Dois cliques rodam "
                          "o comando na hora. Para rodar vários, marque as caixinhas e clique em \"Rodar marcados\".")),
    "files": (("O que é", "As figuras, as tabelas e os PDFs que os comandos geraram. Os mais novos ficam no começo da lista."),
              ("Como usar", "Clique em um arquivo para ver o conteúdo ao lado e ler aqui de qual comando ele veio. Dois cliques abrem o arquivo em outro programa.")),
    "parameters": (("O que é", "Os valores que todos os programas da tese leem, organizados por assunto."),
                   ("Como usar", "Escolha um assunto e mude o valor no próprio campo. Clique em um cartão para ler aqui o que o valor faz e o que rodar depois "
                                 "de mudar. Nada é gravado antes de você clicar em Salvar.")),
    "grid": (("O que é", "O mapa dos experimentos que rodam no grid, com o que já terminou e o que falta."),
             ("Como usar", "Clique em um experimento do mapa ou em uma etapa para ler aqui o que é. O quadro abaixo das etapas mostra o próximo passo e o botão "
                           "dele. As linhas do mapa ligam cada experimento aos que dependem dele.")),
    "pi": (("O que é", "O tempo que cada rede leva para responder em um Raspberry Pi 3, o aparelho pequeno em que o sistema precisa funcionar."),
           ("Como usar", "Ligue o aparelho e siga o botão do próximo passo. A tabela mostra a resposta mais lenta de cada caso.")),
}

SIGNS = (
    ("Seta rosa", "É a sua vez. Há um botão para clicar."),
    ("Triângulo azul", "O grid está trabalhando."),
    ("Relógio laranja-claro", "Você não precisa fazer nada. O experimento está esperando uma vaga no grid ou o fim de outro experimento."),
    ("Exclamação laranja-escura", "Aconteceu um problema. Leia a caixa da etapa para saber o que fazer."),
    ("Cadeado cinza", "Ainda não chegou a hora. Uma etapa anterior precisa terminar."),
    ("Círculo verde cheio", "A etapa terminou."),
    ("Círculo verde vazado", "Os resultados já estavam no repositório, porque o experimento rodou antes de esta janela existir."),
    ("Traço cinza", "Ainda não existe um programa para esta etapa. Os resultados estão guardados."),
    ("Linha contínua", "O experimento de onde a linha sai precisa terminar antes do experimento seguinte."),
    ("Linha tracejada", "O resultado do experimento de onde a linha sai mostra se o experimento seguinte precisa rodar de novo."),
    ("Ponto na linha", "As linhas se juntam ali. Os experimentos à direita dependem de todos os experimentos à esquerda que chegam ao ponto."),
    ("Linha interrompida", "Uma linha passa por cima da outra. As duas não têm ligação."),
    ("Cor da linha", "Cada linha tem a sua cor, de onde ela sai até a ponta das setas. A linha cinza leva ao texto da tese."),
    ("Linha grossa", "Liga a caixa escolhida às outras. Passe o mouse em uma caixa para apagar as linhas que não são dela."),
)


def step(key):
    """The rows that explain a step."""
    return STEPS[key]


# How the settings of the profiles are called in the texts; one that is not here is shown by its own name.
SETTINGS = {
    "training.snn_time_steps": "passos de tempo", "training.membrane_reset": "volta do neurônio depois do disparo",
    "training.surrogate": "curva usada no treino", "training.activation": "função de ativação", "training.batch_normalization": "normalização",
    "training.standardize_features": "características padronizadas", "training.nested_cv": "ajuste da rede dentro do treino", "training.epochs": "épocas de treino",
    "classifier.type": "forma de comparar", "classifier.text_mode": "palavra do teste", "degradation.scope": "gravações alteradas",
    "degradation.level": "grau da alteração", "degradation.profile": "tipo de alteração", "feature_extraction.strategy": "forma de extrair",
    "feature_extraction.handcrafted.wavelet": "wavelet", "feature_extraction.handcrafted.scale": "escala de frequência",
    "feature_extraction.handcrafted.cepstral": "versão cepstral", "feature_extraction.handcrafted.dtwpt_level": "nível da DTWPT",
    "feature_extraction.handcrafted.transform": "forma de ler a gravação", "feature_extraction.autoencoder.encoding": "codificação em pulsos",
    "feature_extraction.autoencoder.surrogate": "curva usada no treino", "feature_extraction.autoencoder.membrane_reset": "volta do neurônio depois do disparo",
    "feature_extraction.autoencoder.encoder_layer_spec": "tamanho da rede", "feature_extraction.autoencoder.voltage_threshold": "limiar de disparo",
    "degradation.break_kind": "tipo de falha", "degradation.breaks_per_second": "falhas por segundo", "degradation.jitter_pct": "variação do tom (%)",
    "degradation.shimmer_db": "variação do volume (dB)", "degradation.f0_depth_pct": "força do tremor (%)"}
VALUES = {"true": "com", "false": "sem", "dsnn": "rede de pulsos", "ann": "rede sem pulsos", "cosine": "conta simples, sem rede", "none": "nenhuma",
          "dependent": "a mesma do treino", "independent": "diferente da do treino", "threshold-dependent": "tdBN", "zero": "a zero",
          "subtract": "subtrai o limiar", "handcrafted": "contas clássicas", "autoencoder": "rede que monta o vetor", "pca": "PCA",
          "probes": "só as do teste", "test": "todas as da pessoa testada", "resynthesis_control": "nenhuma, só passou pelo programa",
          "rough": "áspera", "tremor": "trêmula", "voice_breaks": "com falhas ou saltos", "whisper_mix": "misturada a um sussurro",
          "aphonic": "a voz some", "pitch_jump": "o tom salta"}
BASES = {"coretto2017": "base de Coretto", "biomex2021": "BIOMEX-DB"}
SIGNALS = {"voice": "voz", "eeg": "EEG", "fused": "a fusão dos dois"}
# What only names a profile, is said in another row, or follows from another setting.
QUIET = {"experiment.run_tag", "dataset.source", "dataset.root", "dataset.results_dir", "dataset.modality", "dataset.eeg_condition",
         "dataset.fusion_mode", "selection.rank_modality", "selection.extractor_candidates", "degradation.enabled",
         "feature_extraction.handcrafted.descriptors", "feature_extraction.autoencoder.decoder_layer_spec"}


def _leaves(block, path=""):
    """(dotted name, value) of every setting of a profile."""
    for key, value in block.items():
        if isinstance(value, dict):
            yield from _leaves(value, f"{path}{key}.")
        else:
            yield path + key, value if isinstance(value, str) else json.dumps(value)


def joined(words):
    """a, b e c."""
    return " e ".join(filter(None, (", ".join(words[:-1]), words[-1])))


def _in_order(values):
    """Numbers by size, words by the alphabet."""
    try:
        return sorted(values, key=float)
    except ValueError:
        return sorted(values)


def from_profiles(profiles):
    """The rows for a phase nobody described, from what its profiles declare and from what changes among them."""
    seen = {}
    for profile in profiles.values():
        for key, value in _leaves(profile):
            seen.setdefault(key, set()).add(value)
    changes = []
    for key, values in seen.items():
        if len(values) > 1 and key not in QUIET:
            shown = [VALUES.get(v, v) for v in _in_order(values)]
            few = len(shown) <= 6 and all(len(v) < 40 for v in shown)
            changes.append(f"{SETTINGS.get(key, key)} ({', '.join(shown) if few else f'{len(shown)} opções'})")
    chooses, recognizes = (campaigns.turned_on(profiles, block) for block in ("selection", "classifier"))
    signals = [SIGNALS.get(m, m) for m in sorted(seen["dataset.modality"], key=lambda m: list(SIGNALS).index(m) if m in SIGNALS else 9)]
    rows = [("O que faz", "Testa se dá para confirmar quem é a pessoa, e mede o erro." if recognizes else
             "Compara formas de extrair características, pelo quanto separam uma pessoa da outra. Não treina uma rede de reconhecimento."),
            ("Dados", f"{joined([BASES.get(b, b) for b in sorted(seen['dataset.source'], reverse=True)])}; {joined(signals)}.")]
    if recognizes:
        rows.append(("Como escolhe", f"{INSIDE} {FOLD}" if chooses else FIXED))
    if campaigns.turned_on(profiles, "degradation"):
        rows.append(("Voz alterada", "Parte dos testes usa a voz alterada, para imitar um problema vocal."))
    rows.append(("O que muda", f"De uma configuração para outra: {'; '.join(changes)}." if changes else "Só os dados: a configuração é uma só."))
    return tuple(rows)


def from_script(campaign):
    """The rows for a job script nobody described, from its header."""
    import discovery  # as in campaigns.py
    path = NN / campaign.script
    said = discovery.described(path).get("about") or discovery.summary(path)
    return ((("O que o script diz", said),) if said else ()) + (("Como é enviado", campaign.note),)


def text_of_the_thesis(missing):
    """The rows for the box at the end of a map; missing: [(experiment, why its results are not in the text yet)]."""
    return (("O que é", "O PDF da tese, com os números, as tabelas e os gráficos."),
            ("O que chega aqui", "Os resultados de todos os experimentos deste mapa. Para o desenho ficar simples, só os últimos experimentos têm uma seta até aqui."),
            *(((f"Ainda falta \"{label}\"", f"{why[0].upper()}{why[1:]}.") for label, why in missing) if missing else
              (("O que falta", "Nada. Todos os resultados deste mapa já estão no texto."),)))


def after(campaign, known):
    """The row that says where an experiment's result goes, read from what the others declare."""
    readers = [c.label for c in known.values() if campaign.key in c.needs]
    decided = [c.label for c in known.values() if campaign.key in c.decided_by]
    said = [f"{joined([f'\"{r}\"' for r in readers])} {'usam' if len(readers) > 1 else 'usa'} os dados que ele calcula."] if readers else []
    said += [f"O resultado mostra se {joined([f'\"{d}\"' for d in decided])} {'precisam' if len(decided) > 1 else 'precisa'} rodar de novo."] if decided else []
    return "Depois dele", " ".join(said) or "Nenhum outro experimento depende dele. O resultado vai direto para o texto da tese."


def experiment(campaign, known):
    """The rows that explain an experiment, with its size and what follows it; one without a text is explained from its own files."""
    return (*_experiment(campaign), after(campaign, known))


def _experiment(campaign):
    count = len(campaign.tasks)
    size = ("Tamanho", "1 tarefa." if count == 1 else f"{count} tarefas, e cada uma usa um processador.")
    if campaign.key not in EXPERIMENTS:
        phase = campaign.script == campaigns.THESIS
        rows = from_profiles(campaigns.read_profiles(campaign.key)) if phase else from_script(campaign)
        return (("O que é", f"Um experimento novo, que ainda não tem descrição. A central montou este resumo a partir {'das configurações dele' if phase else 'do cabeçalho do programa'}."), *rows, size,
                ("Ainda falta", f"Falta escrever qual pergunta este experimento responde. Escreva no arquivo explain.py, dentro de EXPERIMENTS, com o nome \"{campaign.key}\"."))
    return (*EXPERIMENTS[campaign.key], size)


def as_text(rows):
    """The rows for a terminal."""
    return "\n".join(f"  {heading}: {text}" for heading, text in rows)


def as_paragraphs(rows, colour):
    """The rows for the window, one paragraph each; colour: of the headings."""
    def safe(text):
        return text.replace("&", "&amp;").replace("<", "&lt;")
    return "".join(f"<p style='margin: 0 0 7px 0'><b style='color: {colour}'>{safe(heading)}.</b> {safe(text)}</p>" for heading, text in rows)
