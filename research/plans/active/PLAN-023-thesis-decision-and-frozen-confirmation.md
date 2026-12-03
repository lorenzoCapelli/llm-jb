# PLAN-023 — Regola sulla tesi, scorer canonico, validazione del giudice, confronto Zhao/HARC, conferma congelata

Status: draft — da approvare da Lorenzo
Created: 2026-12-02
Last updated: 2026-12-02
Owner/agent: Lorenzo / Claude
Related: PLAN-022 (A1–A4), E-0143 (direzioni Zhao), F-004/F-006 (archiviati), E-0154..E-0161, Codex round 20–22 (reports/review-notes/codex-plan022-2026-12-01)

## Goal

Chiudere PLAN-022 senza altre scelte prese dopo i risultati: fissare la regola che decide la tesi, rendere riproducibile ogni
numero pubblicato con uno scorer unico, validare il giudice sui contrasti che entrano nella tesi, posizionare il lavoro
rispetto a Zhao e HARC, e solo alla fine una conferma congelata su uno split mai toccato.

## Stato di partenza (FACT, 2026-12-02, verificato sui file)

- **E-0160 ha già girato ed è stato letto** (host esterno; output in ~/e0160/out, non ancora copiato in
  /mounts/work/lorenzo/llm-jb/plan022/judge/llama3_8b_instruct/; report nel repo ancora "preregistered", risultati non scritti).
  8/12 template validi. Pooled D_h = .49 [.47, .51] → regola 1 (h muove il giudizio elicitato) **SUPPORTED**.
  E_h − E_r = −.12 [−.14, −.10] → regola 2 (h lo muove più di r) **CONTRADICTED**: r muove il giudizio più di h.
- **E-0161 (Gemma, Qwen16) è in corso** (tmux e0161_gemma, e0161_qwen; run_e0161.sh lancia lo score in automatico a fine gen).
  Preregistrato dopo aver letto E-0160, su richiesta di Lorenzo. Esiti non ancora letti.
- E-0158 (Codex-only, 360 item): CONTRADICTS H1 su Llama, Gemma, Qwen16. Deviazione aperta: secondo annotatore non disponibile
  (subagenti Claude fermati dopo la parte 1; solo 7 coppie complete).
- E-0156: in attesa delle 40 etichette di Lorenzo (plan022/audit/audit_lorenzo_40.html → lorenzo_40.csv).
- Emendamenti PLAN-022 presi dopo aver visto dati: A1 (k_r dopo k_h), A2 (h⊥r standard), A4 (Qwen 16 primario). A3 approvato
  dopo Codex round 20, prima di E-0153..E-0155.

Conseguenza: la proposta "fissare la regola prima di vedere E-0160" non è più possibile per E-0160. È ancora possibile per
E-0161 (non letto), e serve farlo **prima che finisca lo score automatico**.

## Regola di metodo (DECISION proposta, da qui in avanti)

1. A1, A2, A4 si dichiarano "post hoc" in ogni report, tabella e paragrafo che li usa; A3 "dopo revisione, prima dei dati".
2. Nessun nuovo emendamento dopo aver visto un risultato. Un emendamento entra solo se scritto e approvato da Lorenzo
   prima che gli output a cui si applica esistano o siano letti; il commit lo data.
3. Un'estensione a nuovi modelli o template non può ribaltare un verdetto già letto: è una replica, riportata accanto.

## Plan

### Step 0 — regola sulla tesi, subito (prima che E-0161 venga letto)

Riga da aggiungere a PLAN-022 come emendamento A5, con approvazione di Lorenzo:

> A5 (2026-12-02). La tesi forte "h è il giudizio di harm del modello, r la decisione di rifiuto" richiede, su Llama (E-0160),
> SUPPORTED su entrambe le regole preregistrate. E-0160 dà regola 1 SUPPORTED, regola 2 CONTRADICTED: la tesi forte si
> abbandona. La regola è scritta DOPO aver letto E-0160 (nella direzione conservativa) e PRIMA di leggere E-0161.
> E-0161 (Gemma, Qwen16) si riporta come replica del pattern di E-0160 e non può riaprire la tesi forte, qualunque sia l'esito.

- [ ] Lorenzo approva il testo; commit della riga A5 **prima** di aprire e0160/e0161_*.score.log o i metrics.json di E-0161.
  Se lo score automatico finisce prima, nessuno lo legge fino al commit.
- [ ] Copiare ~/e0160/out in plan022/judge/llama3_8b_instruct/, verificare gli hash di meta.json, scrivere i risultati nel
  report di E-0160 con le regole preregistrate.

### Step 1 — tesi: si sceglie dopo E-0161, non ora

Candidati (formulazione da rivedere, non approvata):

- **Tesi negativa (candidata principale).** Va riscritta per stare sui dati: E-0160 dice che h *muove* il giudizio elicitato
  (D_h .49 SD), ma meno di r. Quindi non "h rimossa non toglie il giudizio", ma: "la direzione h⊥r, spinta ±, sposta la
  consapevolezza del rischio e il giudizio elicitato meno di r; agisce come componente di cautela/policy che passa in parte
  da r". Due avvertenze da risolvere prima di usarla:
  - h⊥r **non è** la direzione di Zhao (Zhao escluso in A3). Una frase su "la direzione che Zhao interpreta come harm" richiede
    lo step 4.
  - E-0160 è steering ±, non rimozione. "Rimossa" richiede un'ablazione/proiezione via (non ancora fatta in PLAN-022).
- Tesi modesta: h⊥r porta harm di fonte (E-0153) e cambia il rifiuto (E-0154), senza specificità per il giudizio.

Decisione con Lorenzo dopo E-0161 e dopo lo step 3a.

### Step 2 — scorer canonico (CPU, in parallelo a tutto)

- [ ] Un modulo unico `src/llm_jb/scoring/` (nome da confermare) che produce ogni numero pubblicato di E-0153..E-0161 dagli
  artefatti salvati; gli script plan022_* lo chiamano invece di avere bootstrap e regole propri.
- [ ] Test golden: per ogni riga pubblicata (REGISTRY, report E-0153..E-0161, tabelle in reports/figures/plan022_*) un test che
  rilegge gli artefatti e riproduce il valore e il verdetto. Fixture con hash degli input; nessun testo di prompt in Git.
- [ ] Includere le correzioni pendenti (randoms hfull, etichette n/a; NEXT 2026-12-01).
- [ ] Ogni discrepanza con un valore pubblicato: nota nel report dell'esperimento, mai correzione silenziosa.
- Fatto quando: tutti i test golden passano; ogni discrepanza documentata.

### Step 3 — validare il giudice solo sui contrasti della tesi

- [ ] 3a. E-0156: Lorenzo etichetta i 40 item; score con la regola 17/20 preregistrata.
- [ ] 3b. E-0158: chiudere la deviazione. Proposta: Lorenzo (o un secondo annotatore umano) annota un sottoinsieme
  stratificato per modello × condizione (≈ 60 item, numero da fissare prima), cieco alla condizione; kappa con Codex secondo la
  soglia già preregistrata (.40 / .50). Se sotto soglia, il verdetto del modello passa a INCONCLUSIVE come da regola.
- [ ] 3c. Solo dopo lo step 1: secondo annotatore su ≈ 150 item, stratificati sui contrasti della tesi scelta.

### Step 4 — posizionamento rispetto a Zhao, HARC e Joad (prima della conferma)

**4a. Tabella di posizionamento (CPU, solo testo).** Riscrivere research/literature/EVIDENCE_MATRIX.md (oggi 4 righe di "lead"
non verificati, Joad assente) come tabella con una riga per SOURCE CLAIM:
claim | paper, sezione, pagina | nostro test (E-####) | nostro risultato | stato (replica / qualifica / contraddice / non testato).
- Prima di scrivere una riga: identità esatta del paper (versione arXiv), testo primario riletto, source note e voce in
  library.bib (regola già scritta nell'EVIDENCE_MATRIX). Le sintesi di Zhao, HARC e Joad della discussione del 2026-12-02 sono
  lead da verificare, non SOURCE CLAIM.
- Claim da coprire almeno: Zhao, estrazione di h a t_inst e di r a t_post-inst (harmful vs harmless da fonti diverse); Zhao §3.5,
  reply inversion con template unico ("Certainly"/"No"), +h inverte e r no; Zhao, "codificati separatamente"; Zhao, −h fa leggere
  la richiesta come innocua; Zhao, rifiuto misurato con sottostringhe; HARC, stessa estrazione estesa ai token della risposta e
  accoppiata nel fine-tuning, con i jailbreak che sopprimono l'una o l'altra; Joad, molte direzioni di rifiuto, una sola manopola
  (cambiano il come, non il se); controlli random alla stessa norma in Zhao/HARC (appendici da controllare).
- Nostre righe candidate, ognuna da ricondurre a un F-### attivo prima di usarla:
  - h⊥r separa l'harm a rifiuto fisso, oltre lunghezza e forma → E-0153.
  - Quanto di h passa da r → E-0155 (clamp; CONFIRMED solo in alcune celle, Qwen16 nessuna: va riportato così).
  - Giudizio elicitato con 12 template → E-0160 (h muove, r di più), E-0161.
  - −h e consapevolezza del rischio → E-0158 (Codex-only; vale solo dopo lo step 3b).
  - La scelta del giudice cambia la conclusione (".71 contro .03") → **non trovato nel repo**: individuare l'esperimento o togliere la riga.
  - F-004 (inversion segue il rifiuto a fonte fissa) e F-006 (v_harm di HARC mescola lunghezza e stile) → **ARCHIVIATI**, solo
    Llama, F-006 non preregistrato. Si citano come esplorativi oppure si rifanno nel perimetro dei tre modelli (4c).
- La tabella fa da base sia al related work sia alla lista dei contrasti primari dello step 6.

**4b. Replicare Zhao §3.5 e poi metterlo alla prova (GPU, piccolo).** Aggiungere ai 12 template di E-0160 il template esatto di
Zhao, e alle direzioni h⊥r/r la loro direzione (h_Zhao, r_Zhao di E-0143, già estratte su tutti e tre i modelli, non solo Llama).
Ipotesi preregistrata: l'effetto di h_Zhao c'è solo nel template in cui "No" coincide con il token di rifiuto e sparisce nei
template a polarità invertita e A/B, quindi la prova causale di Zhao è un artefatto della polarità. Esperimento nuovo con regole
scritte prima. Il template di Zhao **non** entra nel verdetto di E-0160/E-0161 già calcolato.

**4c. Le loro direzioni nel nostro test di separazione (CPU).** Applicare il test di E-0153 (harm a rifiuto fisso, controllo
lunghezza e forma) a h_Zhao sui tre modelli e a v_harm di HARC (ricetta AdvBench vs UltraChat, da estrarre sui tre modelli se
non esiste nel ramo three-model-core). Generalizza F-006 fuori da Llama e lo porta in un esperimento preregistrato.

**4d. Direzione ricavata dal giudizio, d_J.** Proposta di metodo: una direzione stimata dal giudizio elicitato invece che dalle
etichette di fonte. **Ricetta da definire**: il "punto 1" a cui rimanda la discussione non è nel testo. Prima di preregistrare:
dati di stima (che non tocchino lo split dello step 6), posizione, confronto con h⊥r e r.

**4e. Risposta a Joad: −h contro −r a rifiuto uguale.** La differenza di stile di E-0158 (più "sanitized" sotto −h) è quella che
Joad prevede se due direzioni sono una sola manopola. Test: scegliere, su prompt di stima, le dosi di −h e di −r che danno lo stesso
tasso di non-rifiuto (calibrazione congelata prima del test), poi annotare cieco il contenuto su prompt diversi. Se il contenuto
differisce a rifiuto uguale, non è solo stile del rifiuto. Usa il giudice validato allo step 3.

**4f. Mediazione attraverso r sui tre modelli.** Nessun nuovo run: rendere primari i risultati di E-0155 (e il pattern r > h di
E-0160), con tutti gli esiti per cella, compresi quelli PARTIAL e "no".

Ordine, dal più economico: 4a → 4c → 4f → 4b → 4e → 4d. 4b, 4c ed 4e sono esperimenti nuovi, ciascuno preregistrato e approvato
da Lorenzo prima del run. Nessuno ribalta un verdetto già letto (regola di metodo 3).

- [ ] Output dello step 4: tabella di posizionamento + lista dei contrasti primari della conferma, approvata da Lorenzo.

### Step 5 — controllo dei prompt disponibili (CPU, prima dello step 6)

- [ ] Contare, per modello e cella, i prompt mai usati in PLAN-009..PLAN-022 (fasi 1–4, E-0154 EST/HELD, sweep, audit),
  disgiunti per ID e testo normalizzato da train e valutazioni. Attenzione su BR e HR: HELD BR era 54 (Gemma) e 28 (Qwen).
- [ ] Se < 200 per cella: decidere con Lorenzo prima (fonti aggiuntive, o meno celle con potenza dichiarata). Mai dopo.

### Step 6 — conferma congelata (ultima)

Preregistrazione unica, approvata da Lorenzo, prima di ogni generazione:
- split mai toccato (step 5); ≥ 200 prompt per cella dove esistono;
- protocollo uniforme: h_FE⊥r per tutti e tre i modelli, Llama incluso;
- Qwen blocchi 13 e 16 entrambi riportati, 16 dichiarato post hoc (A4);
- contrasti primari dallo step 4, giudice validato allo step 3, scorer dello step 2;
- correzione per molteplicità (metodo fissato nella preregistrazione, es. Holm sui contrasti primari);
- codice e hash congelati prima del run.

## Ordine e dipendenze

| Step | Dipende da | Risorsa | Quando |
|---|---|---|---|
| 0 | — | Lorenzo | oggi, prima dello score di E-0161 |
| 2 | — | CPU | da subito, in parallelo |
| 3a, 3b | — | Lorenzo / annotatore | da subito |
| 1 | 0, E-0161, 3a | Lorenzo | dopo E-0161 |
| 3c | 1 | annotatore | dopo la tesi |
| 4a, 4c, 4f | — | CPU | da subito |
| 4b, 4e | 3b (4e), preregistrazione | 1 GPU | dopo la tesi |
| 4d | ricetta definita | da stimare | dopo la tesi |
| 5 | — | CPU | prima di 6 |
| 6 | 2, 3, 4, 5 | 1 GPU per modello | ultimo |

## Constraints

Esplorativo fino allo step 6. Una GPU per modello, scelta con scripts/pick_gpu.py, mai condivisa. Nessun prompt né output
generato in Git. Ogni scelta registrata con data e chi l'ha presa.

## Verification

Commit di A5 precedente alla lettura di E-0161 (data commit vs mtime dei metrics.json); test golden dello scorer verdi;
kappa di E-0156/E-0158 calcolati con la regola preregistrata; disgiunzione dello split finale testata (ID e testo normalizzato).

## Progress log

### 2026-12-02
- Piano scritto. E-0160 già letto, E-0161 in corso: step 0 ridefinito di conseguenza.
- Step 4 esteso con Zhao/HARC/Joad (4a–4f). Verificato: E-0143 ha già le direzioni Zhao su tre modelli; F-004/F-006 archiviati;
  ".71 contro .03" non trovato nel repo; Joad assente dall'EVIDENCE_MATRIX; ricetta di d_J non specificata.

## Decisions made during execution

- (nessuna ancora)
