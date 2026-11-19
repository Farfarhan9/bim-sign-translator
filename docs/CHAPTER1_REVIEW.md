# Chapter 1 review – what to fix

**Short answer: CNN-LSTM is a valid choice. Keep it.** But Chapter 1 should say
*which kind* of CNN-LSTM you are building, because there are two very different
versions:

| | Option A: 2D-CNN on video frames + LSTM | **Option B: 1D-CNN on MediaPipe landmarks + LSTM (recommended)** |
|---|---|---|
| Input | Raw images (e.g. 224×224×3 per frame) | 201 numbers per frame (pose + 2 hands x,y,z) |
| Data needed | Thousands of videos per class | Works with tens of videos per class |
| Background / clothes / lighting | Model gets confused by them | Mostly ignored, because MediaPipe only gives coordinates |
| Training on Colab free | Slow, often runs out of memory | A few minutes |
| Model size | 10–100 MB | About 1 MB |
| Matches your Table 1.1 | No (Table 1.1 says MediaPipe → landmarks → classifier) | **Yes** |

Your Table 1.1 already describes Option B (MediaPipe → landmarks → classifier),
so just make the wording match. In Option B the **Conv1D layers** learn short
motion patterns over a few frames, and the **LSTM layers** learn the order of
those patterns across the whole sign. That is still a CNN-LSTM, and the
project's training script also builds a plain-LSTM **baseline**. Comparing the
two in Chapter 5 gives you a stronger evaluation.

---

## Specific corrections

### 1. Section 1.1, last paragraph: name the exact architecture
> *"…specifically a Convolutional Neural Network – Long Short-Term Memory (CNN-LSTM) architecture…"*

**Suggested:**
> "…specifically a hybrid **one-dimensional Convolutional Neural Network and Long Short-Term Memory (1D CNN-LSTM)** model that classifies sequences of hand and upper-body landmarks extracted with MediaPipe…"

### 2. Table 1.1, Real-Time Recognition: hands-only is not enough
You wrote *"utilizes MediaPipe specifically to extract hand landmarks"*. Many BIM
signs, and most **medical** signs in this dataset (pain in the head, stomach,
chest…), depend on **where the hand is relative to the body**. With hand
landmarks only, the model cannot tell "head" from "stomach". Also, *"fed into
the trained machine learning classifier"* is vague.

**Suggested:**
> "…utilizes MediaPipe to extract **hand and upper-body pose landmarks** from each frame. The landmark sequence is normalised and fed into the trained **CNN-LSTM model**, which outputs the predicted BIM sign…"

### 3. Problem statement and scope disagree (continuous vs isolated)
The problem statement complains that existing apps *"fail to support the
**continuous**, real-time translation"*. Then 1.4 limits the scope to **40
isolated signs**. An examiner will ask whether your project solves continuous
translation. Pick one:
- Soften the problem statement to say "…fail to support real-time translation of natural signing…", **or**
- Add one sentence to 1.4: *"Continuous (sentence-level) BIM recognition is outside the scope of this project and is proposed as future work. The 10 continuous phrases in the dataset may be included as whole-phrase classes as an extension."*

### 4. Section 1.4: say what the dataset actually is
The dataset is titled **"Malaysian Sign Language in Medical Context"**
(Kaggle user arkuuu21). Saying it is medical makes your scope sharper and
explains why the sign list looks the way it does.
> "…40 isolated BIM signs **related to the medical/healthcare context**, taken from the public Kaggle dataset *Malaysian Sign Language in Medical Context* (arkuuu21)…"

Also fix the grammar: *"which consists of static and dynamic"* → *"consisting of both static and dynamic signs"*.

### 5. Objective 1: "object-oriented approach" does not fit a DL model
Object-oriented design is a **software design** method (use cases, class
diagrams). It is not a way to design a neural network. Move it to O2:

> **O1:** To design and train a 1D CNN-LSTM deep learning model that recognises 40 selected isolated BIM signs from MediaPipe hand and pose landmark sequences.
>
> **O2:** To develop the BIM recognition and translation application **using an object-oriented approach**, comprising real-time recognition, language output, BIM dataset management, recognition history, user profile and administrative management modules.

### 6. Objective 3: add measurable targets (optional but examiners like it)
> "…in terms of recognition performance (accuracy, precision, recall, F1-score and confusion matrix), **end-to-end response time**, and usability **using the System Usability Scale (SUS)** with target users."

### 7. "Real-time": define it
Processing happens on a server, and a sign takes about 2 s to perform, so the
honest term is **near-real-time**. Add a definition in 1.4, for example:
*"Real-time in this project means a recognised result is returned within about 3 seconds after the sign is completed."*
Your recognition logs (admin dashboard → Recognition Logs → Export CSV) measure exactly this.

### 8. Section 1.4: mention the client–server design
Say where the AI runs: *"The mobile application captures short video clips and sends them to a Python (Flask) server that performs landmark extraction and CNN-LSTM inference, so the app remains lightweight on low-end phones."*

### 9. Thesis outline (1.6) has two errors
- It says **"five chapters"** but lists **six**.
- Chapter 4 is titled *"Results and Discussion"* but described as *requirements and design*.

**Suggested** (check against your faculty template):
1. Introduction
2. Literature Review
3. Methodology
4. **System Analysis and Design** (requirements, use cases, class diagrams, architecture, database design)
5. **Implementation, Testing and Results** (modules, model results, response time, usability)
6. Conclusion

### 10. Module count is fine
2 main + 5 secondary = 7 ✔. For consistency, list the secondary modules in the
same order in the paragraph and in Table 1.1. BIM Dataset Management is first in
the text but last in the table.

### 11. Small wording points
- Use **BIM** consistently. The dataset says "MSL"; mention once that *"BIM is also referred to as Malaysian Sign Language (MSL)"*.
- 1.2, third paragraph: the feedback loop you describe is real now. The app lets users report a wrong result, and admins can add that clip to the dataset for retraining. You can describe this confidently in Chapter 4/5.
