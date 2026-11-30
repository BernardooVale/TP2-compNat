## 1 Introdução

O principal objetivo deste trabalho é desenvolver conceitos chave da Otimização por Enxame de Partículas (PSO, do inglês Particle Swarm Optimization) [1], envolvendo o entendimento e a implementação dos componentes básicos de um PSO, a análise de sensibilidade dos seus parâmetros (como eles afetam o resultado final, a natureza da convergência, a diversidade do enxame, etc.) e procedimentos para avaliação das soluções alcançadas.

O problema a ser resolvido é o ajuste de um classificador dos k vizinhos mais próximos (k-NN) [3]. O k-NN classifica um exemplo pela classe dos k exemplos de treino mais próximos dele. Ele é simples e não tem fase de treinamento, mas é sensível à escolha de k e, principalmente, aos atributos: um atributo que não ajuda a prever a classe entra no cálculo da distância do mesmo jeito que os úteis, e atrapalha a escolha dos vizinhos. Uma forma de contornar isso é dar um peso a cada atributo [4]. Um peso perto de zero praticamente desliga o atributo; um peso alto faz com que ele domine a distância. O PSO de vocês deve procurar, para cada base de dados, os pesos e o valor de k que dão o melhor k-NN. A pergunta central do trabalho é: o k-NN ajustado pelo PSO é melhor que o k-NN padrão, que um k-NN sem pesos com o k bem escolhido e que uma busca aleatória com o mesmo esforço?

### O problema

Sejam $p$ o número de atributos da base e $x$ e $z$ dois exemplos, com os atributos padronizados (média 0 e desvio 1, calculados no treino). O k-NN com pesos usa a distância

$$d(x, z) = \sqrt{\sum_{j=1}^{p} \big(w_j (x_j - z_j)\big)^2}, \tag{1}$$

onde $w_j$ é o peso do atributo $j$. Ela é a distância euclidiana comum, calculada depois de multiplicar cada atributo pelo seu peso. Cada partícula é um vetor $u = (u_1, \ldots, u_p, u_{p+1})$ de $p+1$ números entre 0 e 1, isto é, um ponto de $[0,1]^{p+1}$: as $p$ primeiras coordenadas dão os pesos, e a última, $u_{p+1}$, dá o valor de $k$. Sugerimos decodificá-las assim:

- **pesos:** $w_j = 10^{-3(1-u_j)}$, onde $u_j$ é a coordenada $j$ da partícula. Os pesos ficam entre 0,001 e 1, em escala logarítmica: cada terço do intervalo multiplica o peso por 10, de modo que $u_j = 0, 1/3, 2/3$ e $1$ dão $w_j = 0{,}001$, $0{,}01$, $0{,}1$ e $1$. Se o peso fosse a própria coordenada ($w_j = u_j$), pesos abaixo de 0,01, que praticamente desligam um atributo, ocupariam só 1% do intervalo, e o PSO quase nunca os visitaria; na escala logarítmica, eles ocupam um terço.
- **k:** um número ímpar de 1 a 51, dado pela última coordenada, $u_{p+1}$. O intervalo $[0,1]$ é dividido em 26 faixas de mesma largura, associadas em ordem aos valores de $k$: a primeira, $[0, 1/26)$, dá $k = 1$; a segunda, $k = 3$; e assim por diante, até a última, $[25/26, 1]$, que dá $k = 51$. Isto é, $k = 2\lfloor 26\,u_{p+1}\rfloor + 1$, onde $\lfloor\cdot\rfloor$ arredonda para baixo, com $k = 51$ quando $u_{p+1} = 1$.

### O voto

Encontrados os $k$ vizinhos, cada um vota na sua própria classe. Usaremos um voto com dois ajustes fixos: o voto de cada vizinho vale o inverso da sua distância ao exemplo e, como as bases são desbalanceadas (Seção 3), é multiplicado por um fator que depende do tamanho da sua classe,

$$\text{voto} = \frac{1}{d} \cdot \frac{n}{c\, n_i}, \tag{2}$$

onde $d$ é a distância (com pesos) entre o vizinho e o exemplo, $n$ é o número de exemplos da base de vizinhos (a amostra, no cálculo da fitness; o treino inteiro, no k-NN final), $c$ é o número de classes e $n_i$ é quantos desses $n$ exemplos são da classe $i$ do vizinho. O primeiro fator faz vizinhos mais próximos contarem mais. O segundo compara o tamanho real da classe, $n_i$, com o tamanho que cada classe teria se todas fossem iguais, $n/c$: ele vale 1 numa base balanceada, 2 para uma classe com metade desse tamanho e 0,5 para uma com o dobro. Assim, um vizinho de uma classe rara conta mais que um de uma classe comum. O exemplo é atribuído à classe com a maior soma de votos. Somem uma constante pequena a $d$ para evitar a divisão por zero.

### Critério de avaliação

O critério de avaliação é a **acurácia balanceada**: a média, entre as classes, da fração de exemplos de cada classe que foi classificada corretamente,

$$\text{bacc} = \frac{1}{c} \sum_{i=1}^{c} \frac{a_i}{m_i}, \tag{3}$$

onde, entre os exemplos avaliados (a amostra, na fitness, ou o arquivo de teste), $m_i$ é quantos são da classe $i$ e $a_i$ é quantos destes foram classificados corretamente. Ela dá o mesmo peso a todas as classes: com 900 exemplos de uma classe e 100 de outra, um classificador que sempre prevê a classe majoritária acerta 90% dos exemplos, mas tem acurácia balanceada de apenas $(900/900 + 0/100)/2 = 0{,}5$ (com $c$ classes, $1/c$).

### Fitness

A qualidade de uma partícula é estimada apenas com o arquivo de treino, por **leave-one-out**: cada exemplo é classificado pelos seus $k$ vizinhos entre os demais exemplos, como se fosse um exemplo novo. Como o k-NN não tem fase de treinamento, deixar um exemplo de fora não exige retreinar nada, e o resultado não depende de sortear partições dos dados. Sugerimos, como fitness a ser minimizada,

$$f(u) = 1 - \text{bacc}_{LOO}(w, k), \tag{4}$$

onde $w$ e $k$ são decodificados de $u$ e $\text{bacc}_{LOO}$ é a acurácia balanceada das predições obtidas por leave-one-out. Ao comparar a fitness com o resultado no teste, usem $1 - f$, que está na mesma escala da acurácia balanceada de teste.

O leave-one-out, porém, precisa da distância entre todos os pares de exemplos, cerca de $n^2$ distâncias para $n$ exemplos, e o PSO avalia centenas de partículas. Por isso, a fitness deve ser calculada numa **amostra** do treino, que faz o papel do treino inteiro no leave-one-out: tanto os exemplos classificados quanto os seus vizinhos saem dela. Sugerimos $n = 1.000$ exemplos, sorteados de forma estratificada (mantendo a proporção das classes) uma única vez por repetição, antes da busca, e usados em todas as avaliações dessa repetição.

### O PSO

A cada iteração, cada partícula atualiza a sua velocidade e a sua posição:

$$v \leftarrow \omega\, v + c_1 r_1 \odot (p - u) + c_2 r_2 \odot (g - u), \tag{5}$$

$$u \leftarrow u + v, \tag{6}$$

onde $u$ é a posição atual da partícula, $v$ é a sua velocidade, $p$ é a melhor posição que ela própria já visitou (pbest), $g$ é a melhor posição já encontrada pelo enxame (gbest), $r_1$ e $r_2$ são vetores de números sorteados uniformemente entre 0 e 1, de novo para cada partícula a cada iteração, e $\odot$ é o produto coordenada a coordenada. Em palavras, a nova velocidade soma três parcelas: parte da velocidade anterior, um puxão em direção ao pbest e outro em direção ao gbest. Cada puxão cresce com a distância até o ponto, e a sua intensidade é sorteada separadamente em cada coordenada; por isso, a partícula não se move exatamente em linha reta até o pbest ou o gbest. O coeficiente $\omega$ é a inércia, $c_1$ controla a atração pela própria melhor posição e $c_2$ a atração pela melhor posição do enxame [2]. Cada coordenada da velocidade é limitada ao intervalo $[-v_{max}, v_{max}]$ logo depois de calculada, antes de atualizar a posição: numa iteração, nenhuma coordenada da partícula anda mais que $v_{max}$.

Como ponto de partida, sugerimos 20 partículas, 25 iterações (500 avaliações, contando a avaliação das posições iniciais como a primeira iteração), $\omega = 0{,}7$, $c_1 = c_2 = 1{,}5$ e $v_{max} = 0{,}2$. Terminada a busca, o k-NN final usa os pesos e o $k$ do gbest, com o treino inteiro como base de vizinhos, e é avaliado uma única vez no teste.

### Decisões de Implementação

1. **Como encontrar os vizinhos de forma eficiente.** Como a distância com pesos é a distância euclidiana comum nos atributos multiplicados pelos pesos, basta multiplicar cada coluna pelo seu peso e usar o `NearestNeighbors` do scikit-learn, pedindo $k+1$ vizinhos e descartando o próprio exemplo no leave-one-out. Outra opção é calcular a matriz de distâncias com NumPy, sem laços: como $\|x - z\|^2 = \|x\|^2 + \|z\|^2 - 2\,x \cdot z$, as distâncias ao quadrado entre todos os pares (já com os atributos multiplicados pelos pesos) saem das normas de cada exemplo e de uma única multiplicação de matrizes, que dá os produtos $x \cdot z$ de todos os pares. Arredondamentos podem gerar valores levemente negativos, que devem virar 0 antes da raiz; a função `np.argpartition` encontra os $k$ menores de cada linha, e no leave-one-out basta colocar infinito na diagonal. Evitem calcular as distâncias com dois laços em Python: no nosso teste, isso deixou a fitness mais de 200 vezes mais lenta (uma busca passou de alguns segundos para cerca de 45 minutos).
2. O que fazer com partículas que saem do intervalo $[0, 1]$.
3. Como inicializar posições e velocidades.
4. Como sortear a amostra da fitness e garantir que todos os métodos comparados usem a mesma amostra em cada repetição.
5. Critério de parada.
6. Facilidades para variação de parâmetros: parâmetros hardcoded certamente dificultarão a avaliação dos parâmetros.

O PSO e o voto descrito acima devem ser implementados por vocês; bibliotecas prontas de PSO ou de ajuste de hiperparâmetros não são permitidas. NumPy, pandas e scikit-learn podem ser usados para o restante (busca dos vizinhos, padronização, amostragem estratificada e métricas).

---

## 2 Estudo do impacto dos parâmetros do PSO

O foco deste trabalho será a análise de como os parâmetros do PSO afetam a busca. Todos eles mexem no equilíbrio entre explorar o espaço, visitando regiões novas, e explotar as regiões boas já encontradas, refinando as soluções ao redor do pbest e do gbest. Estudem ao menos os parâmetros abaixo, mudando um de cada vez a partir da configuração sugerida e mantendo sempre o mesmo número de avaliações:

- **Inércia $\omega$.** Ela diz quanto da velocidade anterior a partícula mantém. Com $\omega$ alto, as partículas continuam se movendo na mesma direção e passam por cima das regiões boas; com $\omega$ baixo, elas freiam rápido e se juntam em torno do gbest. Testem valores constantes (por exemplo, 0,4; 0,7 e 0,9) e uma inércia que diminui linearmente ao longo das iterações (por exemplo, de 0,9 a 0,4), para que o enxame explore no começo e explote no fim [2].
- **Coeficientes $c_1$ e $c_2$.** Com $c_1$ maior, cada partícula é puxada mais para a sua própria melhor posição e o enxame se comporta como várias buscas quase independentes; com $c_2$ maior, todas são puxadas para o mesmo ponto. Testem ao menos uma configuração balanceada ($c_1 = c_2 = 1{,}5$), uma cognitiva, que favorece o pbest ($c_1 = 2{,}5$ e $c_2 = 0{,}5$), e uma social, que favorece o gbest ($c_1 = 0{,}5$ e $c_2 = 2{,}5$).
- **Velocidade máxima $v_{max}$.** Ela limita o tamanho do passo. Testem, por exemplo, 0,05; 0,2 e 1 (como as posições estão em $[0,1]$, um passo de tamanho 1 já atravessa o intervalo inteiro, de modo que este último praticamente não limita o movimento).
- **Tamanho do enxame e número de iterações.** Com o mesmo orçamento de 500 avaliações, é melhor um enxame grande com poucas iterações (50 partículas e 10 iterações) ou um pequeno com muitas (10 partículas e 50 iterações)?

### 2.1 Perguntas que o estudo deve responder

Para cada parâmetro, acompanhem, além do resultado final, as curvas da fitness do gbest, da diversidade do enxame e da velocidade ao longo das iterações (ver "Estatísticas importantes", na Seção 4). O estudo deve responder, entre outras, a estas perguntas:

- Quais parâmetros fazem o enxame convergir mais cedo? Em quais ele ainda está explorando quando o orçamento acaba?
- Convergir cedo é ruim? Em que casos?
- Configurações com comportamentos muito diferentes ao longo da busca chegam a resultados finais muito diferentes? A resposta é a mesma nas três bases? Por quê?
- A configuração que dá a melhor fitness também dá o melhor resultado no teste?

### 2.2 Opcional, para quem quiser ir além: topologia

No PSO descrito na Introdução, toda partícula enxerga o gbest de todo o enxame (topologia global). Na topologia em anel, as partículas são dispostas em um círculo, e cada uma enxerga apenas a si mesma e as suas duas vizinhas: no lugar de $g$, a equação da velocidade usa a melhor posição já encontrada por esse grupo de três. Uma boa solução encontrada por uma partícula, então, só se espalha pelo enxame aos poucos, de vizinha em vizinha. Comparem as duas topologias.

---

## 3 Bases de Dados

Três conjuntos de dados serão utilizados neste trabalho, e estão todos disponíveis no Moodle. Cada um possui dois arquivos:

1. `<nome-da-base>-train.csv`
2. `<nome-da-base>-test.csv`

Para tornar o problema mais interessante, as bases foram alteradas artificialmente de duas formas:

**Tabela 1:** Bases de dados disponibilizadas. A última coluna é a razão entre a maior e a menor classe no treino.

| Base     | # atributos | Treino | Teste | Classes | Desbalanceamento |
|----------|-------------|--------|-------|---------|------------------|
| aurora   | 48          | 12.818 | 5.000 | 2       | 17 : 1           |
| boreal   | 30          | 9.876  | 4.755 | 2       | 15 : 1           |
| caatinga | 120         | 2.480  | 1.375 | 11      | 8 : 1            |

- **desbalanceamento:** parte dos exemplos de algumas classes foi retirada apenas do treino. O teste manteve as proporções originais das classes. A acurácia balanceada não depende dessas proporções, e por isso continua comparável entre treino e teste;
- **ruído:** as bases receberam atributos adicionais que não ajudam a prever a classe. Não informamos quantos nem quais. Um bom conjunto de pesos deveria, em princípio, dar peso baixo a eles.

O primeiro arquivo de cada base deverá ser usado para executar o PSO, inclusive para calcular a fitness e os parâmetros da padronização (média e desvio-padrão). Finalizada esta etapa, o k-NN encontrado deverá ser avaliado na base de teste, uma única vez. Neste momento é importante comparar a acurácia balanceada leave-one-out do gbest ($1 - f$) com a de teste, a fim de detectar algum tipo de anomalia. A diferença pode ter os dois sinais: o que faz a estimativa da busca ficar acima do teste (overfitting, por exemplo)? E o que poderia fazê-la ficar abaixo?

Todos os arquivos estão no formato CSV, sem cabeçalho, com atributos numéricos, e a última coluna contém a classe, numerada a partir de 0.

---

## 4 Metodologia Experimental

Lembrem-se de que, ao variar um parâmetro, todos os outros devem ser mantidos constantes, e de que a análise é iterativa: o melhor valor de um parâmetro pode mudar depois que outro for ajustado. Os itens a investigar são:

- **Parâmetros do PSO**, conforme a Seção 2.
- **Tamanho da amostra da fitness.** Repitam a configuração final do PSO com amostras de 250 e de 2.000 exemplos, além da de 1.000. Quanto tempo se ganha ou se perde? A fitness do gbest é uma boa estimativa do resultado no teste em todos os casos? Com 250 exemplos e dezenas de pesos para ajustar, o que pode acontecer?

### Comparações obrigatórias

Sem elas não é possível afirmar que o PSO ajuda. Todas devem ser avaliadas no mesmo teste e, quando fizer sentido, na mesma amostra da fitness:

- o **k-NN padrão** do scikit-learn, `KNeighborsClassifier()` ($k = 5$, voto comum), nos dados padronizados, com o treino inteiro;
- o **k-NN sem pesos:** todos os pesos iguais a 1, o voto da Introdução e o $k$ escolhido pela própria fitness, testando os 26 valores possíveis de $k$ na mesma amostra. Ele isola o efeito dos pesos: o PSO encontra pesos que valem a pena, ou bastava escolher bem o $k$?
- uma **busca aleatória** [5] com o mesmo número de avaliações e a mesma fitness (mesma amostra), sorteando pontos uniformemente em $[0,1]^{p+1}$ e decodificando-os da mesma forma que as partículas. Comparem as duas buscas no teste e também na própria fitness.

Por ser um método estocástico, a avaliação do PSO deve ser realizada com repetições, reportando-se a média e o desvio-padrão. Sugerimos 10 sementes por base nas comparações obrigatórias; no estudo dos parâmetros do PSO, 5 sementes por variante podem bastar para uma primeira análise (lembrando que desvio-padrão alto sugere um número maior de repetições). As comparações entre métodos ficam mais precisas quando feitas por semente: com a mesma semente, os métodos usam a mesma amostra, e a pergunta passa a ser em quantas sementes um método venceu o outro.

Para ter uma ideia do custo: na nossa medição, com os parâmetros sugeridos e amostra de 1.000 exemplos, uma busca levou entre 10 e 20 segundos por base, usando um único núcleo, e uma configuração completa (10 sementes nas 3 bases) levou entre 5 e 10 minutos. Em máquinas mais lentas, ou com implementações menos otimizadas, esse tempo pode ser bem maior. Façam uma execução de teste antes de planejar os experimentos, e aproveitem que execuções com sementes ou bases diferentes são independentes e podem rodar em paralelo.

### Guia sugerido para execução dos experimentos

1. Implementem o k-NN e o leave-one-out. Para conferir: com todos os pesos iguais a 1, $k = 5$ e voto comum (um voto por vizinho), as predições no teste devem coincidir com as do `KNeighborsClassifier()` do scikit-learn (num empate de votos, ele escolhe a classe de menor número).
2. Rodem as comparações obrigatórias com a amostra de 1.000 exemplos e os parâmetros sugeridos do PSO. O PSO ganha do k-NN padrão? E do k-NN sem pesos e da busca aleatória?
3. Estudem os parâmetros do PSO (Seção 2), um de cada vez.
4. Escolham a melhor configuração pela fitness e pelas curvas, e não pelo teste. Com ela, rodem de novo o PSO nas mesmas sementes e comparem com os resultados do passo 2 (o k-NN padrão, o k-NN sem pesos e a busca aleatória não mudam e não precisam ser refeitos). A diferença para a configuração sugerida é maior que a variação entre as sementes? A configuração escolhida é a melhor nas três bases?
5. Investiguem o tamanho da amostra da fitness.
6. Olhem para os pesos encontrados. Pela decodificação, $w_j < 0{,}01$ sempre que $u_j < 1/3$; logo, um ponto sorteado ao acaso já tem cerca de um terço dos pesos abaixo de 0,01. O PSO desliga mais atributos do que isso? Um mesmo atributo recebe pesos parecidos em sementes diferentes? E, na média das sementes, há atributos que ficam quase sempre com peso baixo?

### Estatísticas importantes

Estas estatísticas devem ser coletadas em todas as iterações, inclusive na primeira (as posições iniciais):

1. Fitness do gbest e média das fitness dos pbest;
2. Diversidade do enxame: distância euclidiana média das partículas ao centro do enxame, isto é, à média das posições, medida no espaço $[0,1]^{p+1}$ das partículas (e não nos pesos decodificados). Ela tende a 0 quando as partículas se juntam num ponto e, num enxame espalhado ao acaso, cresce com o número de atributos, por isso não é comparável entre bases;
3. Norma média da velocidade;
4. Fração de partículas que encontraram uma posição melhor que o seu pbest.

Ao fim de cada busca, registrem também a fitness do gbest, o $k$ e os pesos encontrados, a acurácia balanceada de teste e a diferença entre $1 - f$ e a acurácia balanceada de teste. Para a busca aleatória, registrem a melhor fitness a cada 20 avaliações (o custo de uma iteração do PSO com 20 partículas), para comparar a sua curva com a do PSO.

---

## O que deve ser entregue

- **Notebook (.ipynb)** com a implementação e os experimentos. Recomendamos, para facilitar a leitura e o reaproveitamento, que o PSO, o k-NN e a fitness fiquem numa única célula, apenas com imports e definições.
- **Relatório (PDF):**
  - Introdução
  - Implementação: descrição da representação das partículas e da decodificação, do cálculo da fitness e das decisões de implementação
  - Experimentos: análise do impacto dos parâmetros do PSO, comparações obrigatórias e estudo do tamanho da amostra; para cada base, a acurácia balanceada de teste da configuração final (média e desvio-padrão entre as sementes) e o tempo de uma busca
  - Conclusões
  - Bibliografia

A entrega **DEVE** ser feita pelo Moodle na forma de um único arquivo zipado, contendo o notebook e o relatório.

## Considerações Finais

- Os parâmetros listados para execução dos experimentos são sugestões iniciais, e podem ser modificados à sua conveniência.
- Depois da entrega, compararemos em sala os resultados dos grupos, para discutir as diversas decisões de implementação e como elas levam a classificadores melhores ou piores.

## Referências

[1] J. Kennedy e R. Eberhart. Particle swarm optimization. *Proceedings of ICNN'95*, 1995.

[2] Y. Shi e R. Eberhart. A modified particle swarm optimizer. *IEEE International Conference on Evolutionary Computation*, 1998.

[3] T. Cover e P. Hart. Nearest neighbor pattern classification. *IEEE Transactions on Information Theory*, 13(1), 1967.

[4] D. Wettschereck, D. W. Aha e T. Mohri. A review and empirical evaluation of feature weighting methods for a class of lazy learning algorithms. *Artificial Intelligence Review*, 11, 1997.

[5] J. Bergstra e Y. Bengio. Random search for hyper-parameter optimization. *Journal of Machine Learning Research*, 13, 2012.