
# clear-portuguese-writing

Goal
- Write Brazilian Portuguese (thesis, papers, chat replies) that a reader understands on the
  first reading: who did what, and what is new in each sentence, without rereading.
- The thesis committee is mixed (signal processing, computing, possibly biology and
  humanities): a reader outside the field already spends attention on vocabulary; the
  sentence must not charge a second time. Use together with `/didactic-explanation`
  (what to explain) — this guide is about how each sentence carries it.

Trigger
- Writing or revising any Portuguese prose meant for a reader: thesis chapters, captions,
  abstracts, papers, and the page-by-page thesis review.
- When the user says a passage is "confuso", "truncado", "difícil de ler" or rereads a sentence.

Rules

- RULE: THINK_THE_SENTENCE_IN_PORTUGUESE
  DO: Compose every Portuguese text directly in Brazilian Portuguese. Reasoning, code and problem solving may be in
      English; the sentence for the reader may not start there. Take the idea, not an English sentence, and say it as
      a Brazilian would say it aloud to somebody beside them: who, does what, to what, when. This holds for every
      text a person reads: window notices, buttons, help, error messages, chat, thesis, papers.
  AVOID: Translating from English, word by word or in the order of the words. The signs of it:
      - a title or a thing as the agent of a human verb ("\"Tamanho da janela\" não escolheu nada para 2 de 24 partes");
      - a pointer that English allows and Portuguese does not ("daqui", "o de lá", "até elas", "as que faltam", "a primeira:");
      - a command that nobody says ("Amplie o teste até elas"), a calque ("recusam continuar", "pode ser enviada");
      - telegrams without article or verb ("feita com o programa antigo"), and "tarefa(s)" instead of the right plural.
  TEST: Read it aloud. If it sounds like the subtitle of a foreign film, delete it and say the idea again from zero;
      changing words of the translated sentence does not repair it.
  EXAMPLE (command centre, 2026-12-30):
      before: "\"Estudo preliminar: tamanho da janela\" não escolheu nada para 2 de 24 partes daqui. A primeira:
              eegmmidb/fold1. Amplie o teste até elas."
      after:  "Faça o teste que falta. O teste do tamanho da janela ainda não foi feito em 2 das 24 dobras deste
              experimento: eegmmidb/fold1 e fsdd/fold1."
      File names and "fold1" were not the problem; the sentence was.
  WHY: The author: "As coisas escritas em português brasileiro não devem ser pensadas em inglês e depois traduzidas.
      Devem ser pensadas diretamente no português brasileiro. [...] são línguas que funcionam de forma diferente."

- RULE: READER_UNDERSTANDS_FIRST
  DO: Put the reader's understanding above length, number of figures and layout. When a step transforms data,
      show the transformation step by step with ONE real example: what goes in and how many, what is done, what
      comes out and how many, and per what ("seis descritores por faixa", never only "seis descritores"). Split a
      figure or a section into as many parts as it needs.
  AVOID: Compressing two steps into one sentence to save space; a count without its unit of repetition; a real
      example whose sizes were written from memory (take them from the code or from the data).
  TEST: A question of the author about a passage means that the passage failed. The answer goes into the text.
  EXAMPLE (Figure 65, 2026-12-29): "Cada faixa é descrita por seis números" made the author ask how 4 bands give 6
      descriptors. What works: a table with the 4 bands in the rows and the 6 descriptors in the columns, filled
      with the values of one real recording, and "4 faixas x 6 descritores = 24 números".

- RULE: NOTHING_FROM_NOWHERE
  DO: Prepare every concept, variable, symbol, acronym and number before it is used. The reader must already
      know, when it appears: what question it answers, what it is (its definition), how it is calculated or
      where it comes from, and what its values mean. The order is: the problem, the name and the definition,
      the calculation with a small example, and only then its use. If the definition is many pages back, add a
      short recap or a reference to its section at the first use in the chapter.
  AVOID: A letter or a term that surprises the reader. Example (2026-12-29): "$p_{\text{Holm}} \ge 0{,}05$" was
      used about 40 times in chapters 3 to 5 and the text never said what $p$ is. The first correction still
      failed: it said what $p$ means and gave "$p = 0{,}02$", but not how that number is calculated.
  WHY: The author's rule: "nenhum conceito ou variável deve surgir do nada. A leitura deve ser sempre fluida e
      sem surpresas."
  CHECK: For each symbol or term of the passage, search the text for its first occurrence: the definition has
      to be there or before it, in the order in which the document is read.

- RULE: SAY_IT_DO_NOT_POINT_AT_IT
  DO: Write the thing itself: which data, which method, which quantity, which action. Each sentence, and
      each box of a figure, must be understood alone, without looking up another box, step, section or
      paragraph to find out what a word stands for. If the full statement does not fit, cut other content;
      never replace the content by a pointer.
  AVOID: Generic references whose meaning is somewhere else:
      - pointers by number or position: "os passos 5 e 6", "as escolhas do passo 4", "o item anterior",
        "conforme acima", "o primeiro caso";
      - empty nouns with no complement: "o teste", "o resultado", "o método", "a comparação", "a escolha",
        "a configuração", "cada sinal", "outra fonte", "outra cópia", "testes à parte", "análises
        complementares", "um método clássico";
      - "o mesmo X" and "os outros X" when X was not named in the same sentence or the one before;
      - a title that says only the kind of thing ("Comparação", "Preparo") and not what is compared or prepared.
  TEST: Cover everything except the sentence (or the box) and ask of every noun and of every "esse", "o mesmo",
      "outro", "cada": QUAL? DE QUÊ? COM O QUÊ? If the answer is not in what is still visible, rewrite. Do it for
      ALL the sentences or boxes of the passage, not only for the one the author pointed at.
  EXAMPLE (Figure 65, 2026-12-29): the author asked four times what a box meant. "Cada uma contra uma segunda fonte
      dos dados" -> which source? "Um nível para cada sinal" -> which signals, level of what? "O mesmo teste, com o
      vencedor da Fase 00 fixo" -> which test? The correction "Os passos 5 e 6 são repetidos sem as escolhas do
      passo 4" was a pointer again. What works: "O extrator e a rede neural são iguais em todas as dobras. O erro
      desse sistema é comparado com o do sistema montado em cada dobra."
  SAY WHAT IT IS FOR: the box or sentence of a step gives its purpose, not a definition of the tool. "O SQLite é um
      banco de dados" was cut by the author; what the reader needs is "A conversão acelera a leitura dos dados".
  ALLOWED: A section reference AFTER the thing was said, for the reader who wants the details; and a pronoun whose
      noun is in the same sentence.
  WHY: The author: "Você continua colocando textos que são difíceis de entender pelo leitor, que fazem referências a
      coisas genéricas, não faça isso." It applies to the thesis, figures, tables, captions, papers and chat.

- RULE: NUMBERS_ARE_GENERATED_NEVER_TYPED
  DO: Every numeric element of a text (result, count, size, parameter, threshold, percentage,
      table cell, term of a worked equation, number inside a figure or caption) is written by a
      program from its source: the results, the experiment profiles, the database or the code.
      In the thesis: compute the key in
      software/nn/scripts/pipeline/thesis/thesis_build_text_numbers.py (or in the script that
      generates that example, table or figure) and write \tn{key} (\tnen{key} in English).
      The key comes BEFORE the sentence. A number the text needs and no key gives: create the key.
      A count written as a word ("quatro rodadas", "três vezes") cannot be a key, so a CLAIMS
      entry of the same program checks it, and the build stops when it stops being true.
      The text and a table that show the same quantity take it from the same rounded value.
  AVOID: Typing a digit "only this time" because the value is well known, small, or a design
      choice (15 locutores, k = 5, T = 16, 50 épocas, 36 combinações). Those change too, and a
      typed one stays wrong in silence. Checking a typed number with NumPy does not make it
      generated.
  Not numeric elements: digits that belong to a name ("Fase 01", "S01", "BIOMEX-DB", a year in a
      source line) and values quoted from another work, which come from the citation.
  User rule (2026-12-31): "os elementos numéricos do texto jamais devem ser digitados à mão.
      Sempre devem ser gerados programaticamente."

- RULE: OLD_BEFORE_NEW
  DO: Start the sentence with what the reader already knows (the link to the previous
      sentence) and end it with the new information, where the emphasis falls.
      ("Esse nível dá 16 sub-bandas. Cada sub-banda tem 1378,1 Hz de largura.")
  AVOID: Opening with a new term or number the reader has no place for yet.
  Evidence: Gopen & Swan 1990, "The Science of Scientific Writing" (reader-expectation
      analysis, not an experiment).

- RULE: MAIN_IDEA_IN_MAIN_CLAUSE
  DO: Put the result or claim in an independent clause; the first or last sentence of the
      paragraph carries its point.
  AVOID: Hiding the result in a subordinate clause or a parenthesis.
  Evidence: Isakson & Spyridakis 1999, Technical Communication 46(3): readers recall topics in
      independent clauses and in first/last paragraphs more accurately.

- RULE: ACTION_IN_THE_VERB
  DO: Name the agent and put the action in a verb: "A rede classifica os locutores".
  AVOID: Nominalizations chained with "de": "é feita a classificação dos locutores pela
      rede"; "a realização da extração das características".
  Evidence: 1998 study in J. Technical Writing and Communication 28(2), doi
      10.2190/01hd-mhu1-qnx9-r3ye (denominalized text helps native readers focus on the
      important information); Duke scientific-writing lessons.

- RULE: SUBJECT_NEAR_VERB
  DO: Keep subject and verb close; move long qualifiers to a second sentence.
  AVOID: "O vetor, que reúne os seis descritores de cada grupo, calculados sobre os
      coeficientes que a DTWPT deixou em cada sub-banda do nível escolhido, tem 96 valores."
  Evidence: Gopen & Swan 1990.

- RULE: ONE_IDEA_PER_SENTENCE
  DO: One idea per sentence; split when a sentence carries two claims or a chain of
      "que"/"de" whose referent the reader must guess. Vary length for rhythm.
  AVOID: Treating a word count as a law: the 15-20 words often quoted is guidance, not a
      measured threshold. Measured in the thesis (2026-12-16): the author's easy sections
      and Claude's cryptic ones have the same mean length, about 21 words per sentence.
      Length was not what made them hard; the rules below were.

- RULE: ONE_NEW_THING_PER_SENTENCE
  DO: At most one new concept or one new number per sentence; the rest of the sentence is
      made of things the reader already knows.
  AVOID: "Para bark e mel, cada sub-banda p tem sua frequência central f_p mapeada pela
      escala, e o valor resultante é normalizado pelo valor da escala na frequência de
      Nyquist do próprio sinal antes de ser distribuído entre B intervalos" (five new things).

- RULE: NO_ASIDES
  DO: Information goes in its own sentence. A dash pair (---) or a parenthesis may only hold
      something the reader can skip (a citation, an abbreviation, an "e.g.") or the notation tag
      of the term just named: "um traço azul é um pulso (valor 1); um ponto cinza é a ausência
      de pulso (valor 0)". The sentence must be complete without the parenthesis.
  AVOID: Naming a term and its value or symbol in a comma appositive inside a list of
      parallel items ("um traço azul é um pulso, o valor 1; um ponto cinza é a ausência de
      pulso, o valor 0"): the commas read as part of the list and the reader loses where each
      item ends. The author rewrote such a caption with parentheses (2026-12-17).
  AVOID: Dash and parenthesis insertions carrying content. Measured: 12 and 16 dash asides in
      Claude's two cryptic sections against 3 and 4 in the author's sections of similar size.

- RULE: NO_RESTATEMENT
  DO: Say each fact once within a stretch of text (the same paragraph, the neighbouring
      paragraphs, the same subsection). Before adding a sentence, check whether the nearby
      text already lets the reader conclude it (a definition, a list item, a table row); if
      it does, leave it out.
  ALLOWED: Recapping a concept defined many pages earlier, so the reader does not have to
      go back (the user's clarification, 2026-12-17). A short recap with a reference to the
      original section is welcome there.
  AVOID: Sentences that restate the converse or the consequence of what was just said, such
      as a "why A does not serve B" sentence after A and B were each defined by what they
      guarantee. Example removed by the author (2026-12-17, §2.1.9): "A padronização não serve
      para a segunda exigência, porque os seus valores podem ser negativos ou maiores que 1. A
      escala mín-máx não atende à primeira, porque a média dos seus valores não é zero." The
      two list items above it already said that one gives mean 0 and the other values in
      [0, 1]. Also avoid closing summaries of a paragraph ("Cada forma cumpre a sua exigência").
      Also avoid a paragraph that retells a table placed next to it (the author deleted, 2026-12-17,
      a paragraph that listed in prose the three cases the table below showed in rows). Prose near
      a table says only what the table cannot: what to look at, or why.

- RULE: NO_CONTRAST_FOR_EMPHASIS
  DO: State what is done, once: "A média e o desvio-padrão são calculados com o treino."
  AVOID: Pairing a statement with its rejected opposite, "É preciso fazer A. Não B.",
      "A, e não B", "não X, mas Y", "o problema não é X; é Y". The opposite rarely adds
      information and the back-and-forth tires the reader (the author's rule, 2026-12-17).
  Examples rewritten by the author (2026-12-17): the caption "A normalização segue a exigência da
      etapa, não o tipo de rede" became the positive rule "...: se a etapa exige média zero e
      dispersões parecidas, usa-se padronização; se exige valores entre 0 e 1, usa-se escala
      mín-máx"; and "A escolha não depende de a etapa usar pulsos; depende do que a etapa
      exige" was deleted (the table already showed it).
  ALLOWED: Only when the reader would very likely assume B and act on it, and saying so
      prevents a real error (a common misreading that the text must correct). Then name B
      once, in its own sentence, with the reason it fails.

- RULE: PLAIN_DIRECT_HEADINGS
  DO: Name only the topic directly in section, subsection, paragraph and bold lead-in
      headings ("O que os autoencoders e a PCA leem", "O nível de decomposição da
      DTWPT", "Comparação entre as codificações temporais").
  AVOID: Two-part titles with a colon that append a contrastive slogan, verdict or
      editorial commentary ("O que os autoencoders e a PCA leem: o espectro, e não a
      forma de onda", "medido, e não fixado", "medido, e não suposto", "uma previsão
      que não se confirmou"). (Learned from the author's edit, 2026-12-20.)

- RULE: CAPTIONS_STAND_ALONE
  DO: A caption states the rule or the finding of the table/figure in the positive, in
      plain words, and defines every term a column or axis uses that a reader outside the
      field may not know ("A coluna 'Usa pulsos?' indica se a etapa é uma rede neural que
      recebe pulsos (trem de 0 e 1) como entrada"). The reader should get the point from the
      caption without the surrounding paragraph.
  AVOID: A caption that is only a label ("A normalização segue a exigência da etapa") or that
      states its point as a rejected opposite. (The author rewrote such a caption,
      2026-12-17.)

- RULE: NAME_THEN_DEFINE_ONE_PER_PARAGRAPH
  DO: When two or more items are compared, first one short sentence or paragraph that only
      names them ("As duas subseções seguintes comparam duas formas de padronizar: a
      padronização por característica e a padronização por janela."), then one paragraph per
      item that defines it. Repeat the full name when a definition starts, and keep every
      pronoun ("o", "os", "a", "isso") in the same sentence as the noun it refers to.
  AVOID: Splitting a paragraph so that a pronoun loses its antecedent. Found while checking
      the author's edit (2026-12-17): after the split, "calcula-os" no longer pointed to "a
      média e o desvio-padrão", which stayed in the sentence that was moved.

- RULE: ANALOGIES_AND_VERBS_MUST_FIT_THE_LOGIC
  DO: Read an analogy or example as a literal scenario and check that its pieces do not
      contradict each other; pick the verb that fits ("se prepara para uma prova sabendo
      as respostas").
  AVOID: Collocations that cancel themselves ("estuda para uma prova sabendo as respostas
      certas": if the student knows the answers, there is nothing to study). The author
      replaced the verb (2026-12-17).

- RULE: DEFINE_IN_ITS_OWN_SENTENCE
  DO: Introduce a technical term in its own sentence with a verb of definition: "Isso é o
      vazamento de dados (data leakage): informação do conjunto de teste que influencia,
      ainda que indiretamente, o modelo treinado, inflando as métricas de validação."
  AVOID: Defining after a dash ("... --- vazamento de dados: ..."), and "o que"-clauses whose
      referent is ambiguous ("..., o que infla as métricas": o que = the information, the
      influence, or the model?). Use a participle attached to the subject ("inflando") or a
      new sentence. The author made both changes (2026-12-17).

- RULE: DO_NOT_ANNOUNCE_ILLUSTRATIVE_VALUES
  DO: In a concept section, give the example values as the example, with no label about their
      origin: the reader learns the concept from the numbers themselves.
  AVOID: Captions, titles and sentences that say "valores fictícios", "exemplo ilustrativo",
      "dados simulados" for a number that only teaches an idea. (The author removed "valores
      fictícios" from the title and caption of the spike-raster figure, 2026-12-17.)
  ALLOWED: In the practical part (experiments, results), where a reader could take a value for
      a measurement: there, say when something is fictitious or simulated, because it is.
      A simulation that is itself the subject (a LIF neuron driven by a noisy current) is
      named as a simulation, because the reader needs to know what the figure is.

- RULE: NO_INTENSIFIERS
  DO: State the fact and let it carry its own weight.
  AVOID: "exatamente", "justamente", "genuinamente", "trivialmente", "necessariamente",
      "drasticamente", "decisiva", "inteiramente", "de fato", "sim," (9-10 per cryptic section,
      0-1 in the author's).

- RULE: EVERY_PASSAGE_EARNS_ITS_PLACE
  DO: Before writing or keeping a sentence, name the question of the reader that it answers at
      that point of the text. If there is no such question, leave the sentence out. When a passage
      is rewritten, apply the test to each piece of the old text too: old content is not a
      reason to keep it.
  AVOID: Text written for someone auditing the code: design decisions, alternatives that were
      not used, how the implementation was checked, why the program differs from a method the
      reader did not need. That belongs in the wiki or in a code comment.
      Example (removed 2026-12-24, sec:lifImplementado): the Euler step, a method the thesis does
      not use, had a subsection, a figure and a comparison; "duas escolhas próprias" justified
      the program against forms the reader was not asking about.
  ALLOWED: A difference the reader will see and take for an error (an equation that does not
      match the algorithm printed two pages before). One or two sentences, where it shows up.

- RULE: NO_EMPTY_ANNOUNCEMENT
  DO: Say the thing. If items must be listed first, name them ("três operações: o vazamento, a
      soma da entrada e o disparo").
  AVOID: Announcing content without giving it: "com duas escolhas próprias, descritas a seguir",
      "há dois motivos, apresentados adiante". The reader stops to ask which ones.

- RULE: DOUBT_MEANS_CUT_FIRST
  DO: When the author asks "o que é isso?" or "para que serve?", first check whether the passage
      can be deleted with no loss, and say so. Explain it better only if the reader needs it.
  AVOID: Answering a doubt by adding text. On 2026-12-24 the Euler passage and the "duas
      escolhas" were each expanded once before the author had to ask for their removal.

- RULE: FINAL_METHOD_ONLY
  DO: Describe the final method and the final results, with what the reader needs to reproduce them (data, parameters,
      code revision, steps).
  AVOID: The history of the work: how many times an experiment ran, what was corrected, what an earlier version said.
      Every investigation has corrections, and telling them only makes the thesis longer. If a sentence about the
      history is false ("executado numa única rodada", "método congelado"), remove the claim; do not tell the history.

- RULE: FEW_SELF_MENTIONS
  DO: Use the real subject: "o programa", "a rede", "o classificador". Mention the thesis only
      where the author's work must be told apart from the literature.
  AVOID: Repeating "esta tese", "desta tese", "nesta tese", and naming the programming language in
      conceptual text (the author removed both by hand, 2026-12-24).

- RULE: NO_RHETORICAL_FILLER
  DO: Start directly with the technical fact, cause, or derivation.
  AVOID: Empty rhetorical throat-clearing sentences that add zero information to the
      thesis, such as "Essa escolha não é um detalhe:", "A escolha de ... não é
      arbitrária.", "É importante notar que...", "Vale destacar que...". (Learned from
      the author's edits, 2026-12-20.)

- RULE: NO_METAPHORS_IN_CLAIMS
  DO: Say what happens in literal terms: "a distância D não muda quando o ponto se move ao
      longo desse eixo".
  AVOID: "D é cego a...", "o ponto desliza", "o EEG degenera", "reescala linear disfarçada",
      "os dois polos", "motivos que puxam no mesmo sentido", "nenhum número denuncia",
      "a ressalva é silenciosa".

- RULE: DIRECT_ORDER_AND_VISIBLE_AGENT
  DO: Subject-verb-complement order, starting with the concrete subject before temporal or
      gerund/infinitive clauses ("As pregas vocais, ao vibrarem, se abrem e se fecham..."),
      and using active defining verbs ("A taxa de amostragem $f_s$ define as amostras por
      segundo, e $f_{\text{Nyq}}$ a frequência de Nyquist:"). In methods, say who does what
      to what, and state the purpose before listing items ("Para simular a voz disfônica,
      dois tipos de alteração são usados:").
  AVOID: Opening with an adverbial clause that delays the subject ("Ao vibrar, as pregas
      vocais..."), metalinguistic passives ("A taxa de amostragem é escrita $f_s$"),
      unnecessary qualifiers between a noun and its symbol ("o critério clássico, $D_{1,0}$,
      é..."), vague size phrases ("em grupos maiores" instead of "uma quantidade maior de
      sub-bandas"), or bare comma appositives when defining a symbol ("$\alpha$, quão
      parecidos..." instead of "$\alpha$ que significa o quão parecidos..."). Also avoid
      speculative "what-if" detours between a problem and its solution ("Nada falha se a
      correção faltar: ..."). (Learned from the author's edits, 2026-12-19.)
  NOTE: Active voice is preferred, but the evidence on passives is inconclusive (Balling
      2018); fix a passive when it hides the agent or the object, not by reflex.

- RULE: ONE_TERM_PER_CONCEPT
  DO: The same name for the same thing from start to end; define each technical term where
      it first appears; full name before the acronym; no figurative sense.
  AVOID: Synonyms for variety ("bin", "faixa", "grupo" for one object) and rarely used
      foreign words when a Portuguese one exists ("intervalo", not "bin").
  Evidence: Lei 15.263/2025 art. 5 (explain technical terms, full name before acronyms,
      avoid uncommon foreign words); UFRGS/UEMG scientific-writing guides.

- RULE: ESSENTIAL_FIRST_AND_STRUCTURE_VISIBLE
  DO: Put what the reader needs first; use lists and tables when items are parallel;
      calculations go in displayed equations, one step per line, with prose only for the
      reasoning between steps.
  Evidence: Lei 15.263/2025 art. 5; ISO 24495-1:2023 (readers get what they need).

- RULE: TEST_WITH_THE_READER
  DO: Before handing a passage over, read it as an outsider (a biologist reading the wavelet
      part): can they say who did what and what is new, on the first reading? Readability
      indices (Flesch adapted to Portuguese, Martins et al. 1996; NILC-Metrix) may flag the
      heaviest sentences, but they measure the surface only.
  AVOID: Declaring a text clear because it is grammatical or because a formula scored it well.
  Evidence: Lei 15.263/2025 and ISO 24495-1 both require testing comprehension with readers.

Checklist before handing over Portuguese prose
- [ ] Each step that transforms data: one real example, sizes in and out, and "per what"? Split into more parts instead of compressed?
- [ ] Each sentence and each figure box read ALONE: does every noun answer "qual? de quê? com o quê?" there? No "passo 4", "o mesmo teste", "outra cópia", "testes à parte"?
- [ ] Every concept, variable, symbol and number: was it prepared before (question, definition, how it is calculated, what its values mean)? First occurrence searched in the text?
- [ ] Every number generated by a program (\tn key, generated table or figure), none typed by hand? Counts in words covered by a CLAIMS entry?
- [ ] For each sentence: which question of the reader does it answer here? None: cut it.
- [ ] No unused alternatives, design justifications or implementation checks in the text?
- [ ] No announcement of items without naming them ("duas escolhas, descritas a seguir")?
- [ ] "esta/desta/nesta tese" only where the author's work must be told apart?
- [ ] Each sentence brings at most one new concept or number?
- [ ] No content inside dashes or parentheses; no intensifiers; no metaphors?
- [ ] No empty rhetorical filler sentences ("não é um detalhe", "não é arbitrária", "vale destacar")?
- [ ] No "A, não B" / "não X, mas Y" contrasts unless they correct a likely misreading?
- [ ] Headings name only the topic directly, without colon slogans or "A, e não B" subtitles?
- [ ] Caption states the point positively and defines the table's terms?
- [ ] Items to compare named first, then one paragraph per item; every pronoun next to its noun?
- [ ] Analogy read literally without contradiction; term defined in its own sentence, not after a dash?
- [ ] No prose that retells an adjacent table?
- [ ] In a concept section, no label saying the example values are fictitious?
- [ ] No sentence the reader could already conclude from the nearby text (converse, consequence, summary)? Recaps of concepts from far back are fine.
- [ ] Each sentence starts from known information and ends on the new one?
- [ ] Results and claims in main clauses, not in subordinates or parentheses?
- [ ] Actions in verbs with a named agent, not in "a realização da ..." nominalizations?
- [ ] Subject close to its verb; no chain of "que"/"de" with a guessed referent?
- [ ] Subject placed before "ao + infinitivo" clauses; purpose stated before lists; active defining verbs ("define") instead of "é escrita"; no speculative "Nada falha se..." detours between problem and solution?
- [ ] One name per concept, every term and acronym defined where it first appears?
- [ ] Calculations displayed as equations, step by step?
- [ ] Read as an outsider to the field: understood on the first reading?

Evidence status (2026-12-16 search)
- Strongest support: order of information (old->new, main clause) and action in the verb.
- Guidance without solid experimental base: sentence length limits, blanket active voice
  (Balling 2018, J. Technical Writing and Communication: evidence on writing advice and
  comprehension is scarce and, for passives, inconclusive).
- Several sources were read from abstracts or syntheses only; read the originals before
  citing any of them in a text.
