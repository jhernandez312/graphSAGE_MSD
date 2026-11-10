"""Package measured charts and presenter notes into an eight-page PDF briefing."""
import json
from pathlib import Path

from PIL import Image
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"output/team_briefing"
PDF=ROOT/"output/pdf/topology_accuracy_team_briefing.pdf"
W,H=960,540
INK="#172b43"; MUTED="#526477"; GREEN="#078574"; BLUE="#3769a0"; ORANGE="#c96724"


def paragraph(c,text,x,y,width,size=13,color=INK,bold=False):
    style=ParagraphStyle("body",fontName="Helvetica-Bold" if bold else "Helvetica",
                         fontSize=size,leading=size*1.35,textColor=colors.HexColor(color))
    p=Paragraph(text,style)
    _,height=p.wrap(width,500)
    p.drawOn(c,x,y-height)
    return height


def frame(c,index,section,title,subtitle):
    c.setFillColor(colors.HexColor("#f5f7fa"));c.rect(0,0,W,H,fill=1,stroke=0)
    c.setFillColor(colors.HexColor(GREEN));c.rect(36,H-34,30,3,fill=1,stroke=0)
    paragraph(c,f"{index:02d} / {section.upper()}",77,H-25,800,10,MUTED,True)
    paragraph(c,title,36,H-53,888,27,INK,True)
    paragraph(c,subtitle,36,H-93,888,12,MUTED)
    c.setStrokeColor(colors.HexColor("#d4dde6"));c.line(36,27,924,27)
    paragraph(c,"Topology-only room classification | Development results | 28 Oct 2026",36,18,820,8,MUTED)
    c.setFont("Helvetica-Bold",9);c.setFillColor(colors.HexColor(MUTED));c.drawRightString(924,10,f"{index} / 8")


def image(c,name,box=(36,102,888,306)):
    path=OUT/"charts"/(name+".png")
    x,y,w,h=box
    iw,ih=Image.open(path).size
    factor=min(w/iw,h/ih)
    dw,dh=iw*factor,ih*factor
    c.setFillColor(colors.white);c.roundRect(x,y,w,h,8,fill=1,stroke=0)
    c.drawImage(str(path),x+(w-dw)/2,y+(h-dh)/2,width=dw,height=dh,mask="auto")


def note(c,text,source):
    paragraph(c,text,38,88,884,12,INK)
    paragraph(c,source,38,43,884,8.4,MUTED)


def main():
    metrics=json.loads((OUT/"sources_and_metrics.json").read_text())
    assert metrics["protocol"]["test_nodes"]==24310
    PDF.parent.mkdir(parents=True,exist_ok=True)
    c=canvas.Canvas(str(PDF),pagesize=(W,H))
    c.setTitle("Topology-only room classification - results and next steps")
    c.setAuthor("GraphSAGE / Swiss dwellings experiment")
    pages=[
      ("Main result","Better reference accuracy; limited generated-graph gains",
       "Exact and tolerant scores use the same predictions. Only Bedroom / Livingroom swaps are accepted.",
       "01_accuracy_overview",
       "Reference exact accuracy: <b>+4.13 percentage points</b> (conditional 95% interval: +3.37 to +4.88). Component GraphRNN exact accuracy: <b>+1.40 points</b> (+1.10 to +1.69), with poorer room coverage.",
       "Source: evaluation.json. Baseline and selected options use three-model ensembles; generated scores average three sampling seeds. Different options were selected for reference and generated inputs."),
      ("Component separation","Independent components help modestly",
       "Matched corrected-order retraining: same parent split, six structural features, three initialization seeds.",
       "02_component_separation",
       "Separation improves mean exact accuracy from <b>56.06% to 57.19%</b>. It isolates message passing and structural features, while room-type ambiguity remains. Training / validation / test: <b>4,115 / 457 / 800 parents</b>.",
       "Source: component_comparison_v2/comparison.json. Bars are means of individual-model scores; whiskers are seed standard deviations, not confidence intervals. These differ from ensemble scores on other pages."),
      ("Model comparison","The strongest reference model does not transfer",
       "All values below are exact room accuracy on the same evaluation inputs.",
       "03_model_transfer",
       "The reference winner uses <b>35 structural features, four GraphSAGE layers, and a three-model ensemble</b>. Its component-GraphRNN score falls to 31.80%, below the corrected baseline's 34.60%. More capacity alone did not solve the generated-graph task.",
       "Source: evaluation.json. Twelve candidate approaches and 24 candidate training runs; model policies and ensembles selected using validation parents before this test evaluation."),
      ("Room coverage","Overall accuracy can hide failing room classes",
       "Recall is the fraction of each actual room type identified correctly; every room is shown.",
       "04_room_recall",
       "On reference graphs, living-room recall rises <b>50.2% to 65.4%</b> and kitchen recall <b>18.1% to 30.1%</b>. On component GraphRNN outputs, calibration reduces kitchen / bathroom recall to <b>0.40% / 1.53%</b>.",
       "Source: evaluation.json; fine-label recall, including missing generated nodes as errors. Reference macro F1 rises 44.56% to 52.23%; generated calibrated macro F1 falls 22.98% to 20.45%."),
      ("Confusion","The higher generated score favors Bedroom / Livingroom",
       "Component GraphRNN outputs: each row totals 100%; the final column contains missing generated nodes.",
       "05_generated_confusion",
       "Calibration increases overall tolerant accuracy to <b>40.45%</b>, while many kitchens, bathrooms, and storage rooms become bedrooms. Present it as an <b>overall-score tradeoff</b>; identification of those rooms remains poor.",
       "Source: evaluation.json; confusion matrices summed across three generated sampling seeds. Cells show rounded percentages. Fine labels are shown; Bedroom / Livingroom equivalence applies only to tolerant accuracy."),
      ("Robustness","Edge-noise training helps a controlled stress test",
       "Randomly delete 20% of reference edges, retain node identities and labels, and rebuild all structural features.",
       "06_noise_robustness",
       "The noise-trained model reaches <b>49.14% exact accuracy</b>, versus 39.77% for the baseline: <b>+9.37 points</b> (conditional 95% interval: +8.74 to +10.00). Its component-GraphRNN score is only 33.35%.",
       "Source: evaluation.json. This is a controlled corruption experiment, not a GraphRNN accuracy gain. The distinction suggests that the training corruption does not fully represent the generated-input task."),
      ("Structural ambiguity","Different rooms can have identical topology",
       "Actual test example: parent 2587, component 1. Both panels show the same four-node input topology.",
       "07_topology_ambiguity",
       "Kitchen, bathroom, and bedroom leaves have <b>identical 35-feature rows and equivalent neighborhoods</b>. Deterministic permutation-equivariant GraphSAGE gives them the same prediction. Bedroom / Livingroom tolerance does not resolve this example.",
       "Source: corrected dataset and exported reference ensemble; reproduced in ambiguity_example.json. Red borders indicate incorrect labels. Labels are evaluation targets, never model inputs."),
    ]
    for index,(section,title,subtitle,chart,takeaway,source) in enumerate(pages,1):
        frame(c,index,section,title,subtitle)
        image(c,chart)
        note(c,takeaway,source)
        c.showPage()

    frame(c,8,"Team decisions","Next work: protect room coverage and clarify the target",
          "Proposed experiments below are next steps, not measured improvements.")
    cards=[
      (36,"1. Define success",BLUE,
       "Report exact accuracy, Bedroom/Livingroom-tolerant accuracy, macro F1, and per-room recall together.<br/><br/>Choose minimum acceptable kitchen and bathroom recall on validation before selecting an overall-score winner."),
      (338,"2. Target the generated input",GREEN,
       "Agree whether the goal is unpaired graph generation or reconstruction of a specific input.<br/><br/>For reconstruction, preserve node identity through generation. For unpaired generation, add distribution and structural-validity measures; paired room accuracy is an alignment diagnostic."),
      (640,"3. Confirm generalization",ORANGE,
       "Design corruption using measured generated-topology changes, then compare against the corrected baseline under the room-coverage criteria.<br/><br/>Freeze the full pipeline and evaluate a new untouched holdout.")]
    for x,title,color,text in cards:
        c.setFillColor(colors.white);c.roundRect(x,170,284,246,8,fill=1,stroke=0)
        c.setFillColor(colors.HexColor(color));c.rect(x,404,284,5,fill=1,stroke=0)
        paragraph(c,title,x+16,388,252,17,color,True)
        paragraph(c,text,x+16,351,252,13)
    paragraph(c,"What we can claim",36,148,250,13,INK,True)
    paragraph(c,"Richer topology and deeper GraphSAGE improve reference classification. Independent components give a modest gain. Generated-graph accuracy and room coverage remain limited.",36,126,888,13)
    paragraph(c,"Evidence limits: 24,310 test nodes in 1,386 components / 800 parents. This test set informed earlier development. Generated samples are unpaired and matched using reference topology and supplied node counts. Intervals are conditional on fitted models and fixed samples.",36,78,888,10,MUTED)
    paragraph(c,"Sources: evaluation.json, search.json, component_comparison_v2/comparison.json. Verified paths and hashes: sources_and_metrics.json. Full presenter notes: TEAM_BRIEFING.md.",36,42,888,8.3,MUTED)
    c.showPage();c.save()
    assert len(PdfReader(PDF).pages)==8

    notes="""# Team briefing: topology-only room classification

Prepared 28 October 2026. Suggested length: 8-10 minutes.

## Opening statement

We improved room classification when the reference topology is available. That improvement did not carry over to GraphRNN outputs. The highest generated-graph overall score relies on a class-biased decision rule and identifies kitchens and bathrooms poorly. We should judge generated-graph progress using room coverage alongside accuracy.

## 1. Main results

Use `charts/01_accuracy_overview.png`.

| Input | Baseline exact | Selected exact | Baseline tolerant | Selected tolerant |
|---|---:|---:|---:|---:|
| Reference | 57.33% | 61.46% | 60.69% | 64.43% |
| Original GraphRNN | 35.77% | 36.86% | 39.46% | 41.46% |
| Component GraphRNN | 34.60% | 36.00% | 37.98% | 40.45% |

Say: "Tolerant accuracy accepts only Bedroom/Livingroom swaps. All other errors, and missing generated nodes, still count as wrong. The same predictions produce exact and tolerant scores. Reference and generated inputs use different validation-selected options."

## 2. What we changed

Use `charts/02_component_separation.png`.

- Fixed label/feature row ordering and retrained on corrected data.
- Processed input connected components independently; split by parent before expanding components.
- Compared class weighting, greater model capacity, 35 structural features, an MLP control, deeper GraphSAGE with concatenated layer representations, mean/max aggregation, group-aware loss, and edge-noise training.
- Compared individual models and probability ensembles across three seeds.
- Tested grouped probability decoding and seven group calibration offsets using generated validation graphs.
- GraphRNN generator weights and cached test samples were unchanged by this accuracy search.

Say: "The matched component experiment gives 56.06% to 57.19%, a 1.13-point gain. These are means of single-model results. The main results table uses ensembles, so its baseline is 57.33%."

## 3. What worked, and where

Use `charts/03_model_transfer.png`.

Say: "The reference winner has 35 topology-derived features, four GraphSAGE layers, width 64, and three models. It improves reference exact accuracy by 4.13 points and macro F1 by 7.67 points. The same model drops from 34.60% to 31.80% on component GraphRNN outputs relative to the baseline. Extra capacity did not solve transfer to generated graphs."

This compares full configurations; it does not isolate the causal contribution of each feature or architecture change.

## 4. The important tradeoff

Use `charts/04_room_recall.png` and `charts/05_generated_confusion.png`.

Say: "On reference graphs, living-room recall improves from 50.2% to 65.4%, kitchen recall from 18.1% to 30.1%, and bathroom recall from 26.4% to 27.7%. The calibrated generated option improves overall scores by predicting Bedroom/Livingroom more often. On component GraphRNN inputs, kitchen recall falls from 5.57% to 0.40%, bathroom recall from 22.13% to 1.53%, and macro F1 from 22.98% to 20.45%. That is not a solution to the kitchen/bathroom confusion."

Recall means: of all true rooms in a class, what fraction received the exact class label? Macro F1 averages class F1 scores equally and helps expose poor coverage of less frequent classes. Confusion rows show actual rooms; columns show predictions.

## 5. Noise training

Use `charts/06_noise_robustness.png`.

Say: "With 20% random reference-edge deletion, the noise-trained model improves exact accuracy from 39.77% to 49.14%. But it reaches only 33.35% on component GraphRNN outputs. Controlled edge-noise robustness does not guarantee generated-graph accuracy. The mismatch is a reason to investigate the generated-input distribution, not proof that one specific edge error causes every room error."

## 6. Why topology alone has limits

Use `charts/07_topology_ambiguity.png`.

Say: "This is an actual test component, not an invented illustration. Its kitchen, bathroom, and bedroom occupy symmetric leaf positions connected to one corridor. Their 35 input features are identical. This deterministic GraphSAGE model must give them identical predictions. More epochs or a different node ordering do not add information that distinguishes these leaves."

The example is checked against the newly exported reference ensemble. Red borders mark actual errors. True room labels are displayed for explanation and are never input features.

## 7. Protocol and limitations

- Training: 4,115 parents. Validation: 457 parents. Test: 800 parents, 1,386 input components, 24,310 nodes.
- Twelve candidate approaches; 24 candidate training runs, in addition to the corrected baseline comparison. Seeds 42/43/44; generated test results average sampling seeds 42/43/44.
- Input features come only from topology. No geometry, zoning, room labels, or arbitrary node identifiers are model features.
- Model, ensemble, decoder, and calibration selection used validation; choices were frozen before this evaluation.
- Earlier analysis used this test set. Treat these as development results and confirm on a new untouched holdout.
- GraphRNN samples are unpaired. Room scores use reference-assisted topology alignment and supplied reference node counts. Alignment uses edges, not room labels. These are optimistic diagnostics, not reconstruction accuracy.
- Reported paired 95% bootstrap intervals resample parents and condition on fitted models and fixed generated samples; they exclude search, training, and alignment uncertainty.

Useful intervals: reference exact improvement +4.13 points [3.37, 4.88]; component GraphRNN calibrated exact improvement +1.40 [1.10, 1.69]; tolerant improvement +2.47 [2.16, 2.76]. These establish conditional score differences, not good identification of every class.

## 8. Decisions to ask the team to make

1. Set the primary target: unpaired realistic generation, or identity-preserving reconstruction of a particular graph.
2. Agree on minimum kitchen/bathroom recall and macro F1 alongside overall and tolerant accuracy, before selecting another model on validation.
3. Measure generated topology and feature shifts; use them to design a more representative corruption or generation experiment.
4. Freeze the resulting pipeline and test a new holdout.

Suggested closing: "We have a better reference-topology classifier and stronger controlled-noise robustness. The generated pipeline still produces weak room-specific predictions, and the highest overall score sacrifices class coverage. The next experiment should optimize the generated-input task under explicit room-coverage requirements."

## Files to share

- Presentation-ready PDF: `../pdf/topology_accuracy_team_briefing.pdf`
- Seven reusable figures in `charts/`, each as PNG and editable SVG.
- `headline_metrics.csv`, `room_recall.csv`, `ambiguity_example.json`.
- `sources_and_metrics.json`: exact local source paths, source hashes, and protocol.
- Detailed experiment: `../../results/topology_accuracy_search_v2/RESULTS.md`.

Use PNG files for slides and SVG files for editing in a vector editor. No additional model training or model changes were performed to create this briefing.
"""
    (OUT/"TEAM_BRIEFING.md").write_text(notes)
    print(f"Created {PDF} (8 pages) and presenter notes.")


if __name__=="__main__":
    main()
