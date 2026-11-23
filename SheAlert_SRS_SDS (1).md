# SheAlert: Software Requirement Specification (SRS) & Software Design Specification (SDS)

**An Automatic Women Safety System Using Sensors, Audio, and Camera**

- **Institution:** Air University, Islamabad, Department of Creative Technologies
- **Programme:** Bachelor of Science in Artificial Intelligence (2023–2027)
- **Version:** 1.0 (October 2026)

**Submitted by**

| Name | Roll No. |
|---|---|
| Moaz Hassan Khan Manj | 231168 |
| Mahad Jokhio | 231242 |
| Hunain Ahmed | 231156 |

- **Supervisor:** Dr. Samana Batool, Assistant Professor
- **Co-Supervisor:** Dr. Madiha Yousaf, Assistant Professor
- **Industrial Supervisor:** Maryam Aamir Ashraf, Associate Data Scientist

> Converted from the PDF `SheAlert_SRS_SDS_final (4).pdf` (141 PDF pages) for use as codebase context.
> `<!-- page N -->` comments mark the PDF page and are invisible when rendered.
> Text inside diagrams is given as plain text in `text` code blocks (layout is approximate).
> The UI mockup screenshots (Figs. 4.10 to 4.13) were read with OCR, so their text is noisy.

---

<!-- page 1 -->

<!-- page 2 -->

## Revision History

Every submitted revision of this document is recorded below.

| **Name** | **Date** | **Reason for Changes** | **Version** |
|---|---|---|---|
| Moaz Hassan Khan Manj, Mahad Jokhio, Hunain Ahmed | October 2026 | First complete SRS and SDS submission, written from the scope document Version 2.1 | 1.0 |

<!-- page 3 -->

## Application Evaluation and Review History

The table records the comments given by the evaluation panel on the scope document, and the action the team took on each one. The same four comments are the reason Version 2.0 and Version 2.1 of the scope document exist.

| **Comments by Committee** | **Action Taken** |
|---|---|
| Comment 1: Training an LSTM autoencoder on normal daily activities may produce many false positives. It is better to train it as a multiclass problem. | The autoencoder was replaced by a supervised multiclass LSTM with four classes: Normal Activity, Fall/Collapse, Struggle/Resistance and Forced Movement. Training data comes from UCI HAR, WISDM, MobiAct and UniMiB SHAR, plus original volunteer recordings for the two assault-related classes. The autoencoder is kept only as a baseline in the ablation study (FR-2.1, FR-2.7, OB-1). |
| Comment 2: The dataset target is very small, and it is difficult to add diversity even with data augmentation. | Three Urdu emotional speech corpora (UrduSER, UrduSpeech, SEMOUR) were added, together with CREMA-D, RAVDESS, the AudioSet scream subset, ESC-50 and UrbanSound8K. The target for original recordings was raised to 800–1,000 clips from 20–30 volunteers in six real environments. Augmentation is used only to reduce overfitting, not to create diversity (FR-4.0 to FR-4.2, OB-2). |
| Comment 3: An F1-score of 0.8 or more can be reached on this data split, but it does not prove robustness. | All fixed F1 targets were removed. Both models are now evaluated with 5-fold cross-validation that keeps subjects (or speakers) apart, and the mean and standard deviation are reported. The audio model is also tested on one acoustic environment that is never seen in training, and the generalisation gap is reported (OB-1, OB-2, FR-2.3, FR-4.4). |
| Comment 4: Battery consumption will be a serious issue. Fixing a solution before starting the project is not a good approach. | Battery drain is now treated as an expected risk, not a solved problem. No consumption figure is promised. Three pipeline configurations will be measured on three device tiers with Android Battery Historian, and the final pipeline is chosen from those results. A noise cancellation stage (FR-3.0) and the three-tier audio cascade are the planned mitigation (OB-5, FR-3.4, LM-9). |
| Comments given at the scope presentation (if any) | _To be confirmed._ |

<!-- page 4 -->

## Approval

| **Role** | **Name** | **Signature** | **Date** |
|---|---|---|---|
| Supervisor | Dr. Samana Batool | | |
| FYP Head | Dr. Samana Batool | | |

<!-- page 5 -->

<!-- pages iv-viii -->

## Table of Contents

- **1 Introduction** (p. 1)
  - 1.1 Purpose (p. 1)
  - 1.2 Scope (p. 2)
  - 1.3 Modules (p. 4)
  - 1.4 Definitions, Acronyms and Abbreviations (p. 5)
  - 1.5 Document Overview (p. 8)
- **2 Overall Description and Requirements Elicitation** (p. 9)
  - 2.1 Product Perspective (p. 9)
  - 2.2 User Classes and Characteristics (p. 10)
  - 2.3 Operating Environment (p. 11)
  - 2.4 Design and Implementation Constraints, Assumptions and Dependencies (p. 12)
    - 2.4.1 Constraints (p. 12)
    - 2.4.2 Assumptions (p. 14)
    - 2.4.3 Dependencies (p. 15)
  - 2.5 Requirement Identifying Techniques (p. 16)
- **3 Software Requirements Specification** (p. 20)
  - 3.1 Functional Requirement Catalogue (p. 20)
  - 3.2 Functional Requirement Specification (p. 23)
    - 3.2.1 Use Case Specification (p. 39)
  - 3.3 Business Rules (p. 47)
  - 3.4 Non-Functional Requirements (p. 49)
  - 3.5 External Interface Requirements (p. 51)
- **4 System Design** (p. 54)
  - 4.1 Design Methodology and Software Process Model (p. 54)
  - 4.2 Architectural Design (p. 55)
    - 4.2.1 Architecture Style (p. 55)
    - 4.2.2 Decomposition (p. 56)
    - 4.2.3 Deployment View (p. 56)
    - 4.2.4 Architecture Decision Records (p. 57)
  - 4.3 Design Models (p. 58)
    - 4.3.1 Component Diagram (p. 59)
    - 4.3.2 Data Flow Diagrams (p. 59)
    - 4.3.3 Sequence Diagram of the SOS Flow (p. 59)
    - 4.3.4 State Diagram of the Confirmation Window (p. 61)
    - 4.3.5 Activity Diagram of the Audio Cascade (p. 62)
  - 4.4 Data Design (p. 62)
    - 4.4.1 Entity Relationship Diagram (p. 63)
    - 4.4.2 Data Dictionary (p. 63)
    - 4.4.3 Normalisation, Keys and Constraints (p. 65)
  - 4.5 Human Interface Design (p. 65)
  - 4.6 Security, Error Handling and Logging Design (p. 67)
  - 4.7 Risk Analysis and Sprint Plan (p. 73)
  - 4.8 AI/ML-Specific Design Artifacts (p. 76)
    - 4.8.1 AI/ML Development Pipeline (p. 76)
    - 4.8.2 Model Architecture (p. 78)
- **5 Implementation and Deployment** (p. 81)
  - 5.1 Algorithms (p. 81)
    - 5.1.1 Sliding Window and Normalisation (p. 82)
    - 5.1.2 Noise Cancellation (p. 82)
    - 5.1.3 Three-Tier Audio Cascade (p. 83)
    - 5.1.4 Two-Stage YAMNet Fine-Tuning (p. 84)
    - 5.1.5 Late Fusion with Adaptive Weights (p. 85)
    - 5.1.6 ROC Threshold Selection (p. 86)
    - 5.1.7 Confirmation Window with PIN (p. 86)
    - 5.1.8 SOS Delivery with SMS Fallback (p. 87)
  - 5.2 External APIs and SDKs (p. 88)
  - 5.3 REST API Specification (p. 89)
  - 5.4 Implemented User Interface (p. 92)
  - 5.5 Deployment (p. 92)
  - 5.6 Inference and Deployment Architecture (p. 93)
- **6 Testing, Evaluation and Conclusion** (p. 96)
  - 6.1 Unit Testing (p. 96)
  - 6.2 Functional Testing (p. 100)
  - 6.3 Business Rules Testing (p. 103)
  - 6.4 Integration Testing (p. 104)
  - 6.5 Non-Functional Testing (p. 106)
  - 6.6 Test Summary and Defect Log (p. 108)
  - 6.7 Requirements Traceability Matrix (p. 110)
- **Data Provenance and Evaluation (AI and ML)** (p. 114)
  - 6.8 Conclusion, Limitations and Future Enhancements (p. 118)
- **References** (p. 121)
- **A Use Case List** (p. 123)
- **B Glossary** (p. 124)
- **C Items To Be Confirmed** (p. 125)
- **D Sample Test Data** (p. 126)

## List of Figures

- Fig. 2.1: Context diagram of SheAlert (p. 9)
- Fig. 2.2: Relationship of the nine modules (dashed box is optional) (p. 10)
- Fig. 3.1: Use case diagram of SheAlert (p. 40)
- Fig. 4.1: Layered and event-driven architecture of SheAlert (p. 55)
- Fig. 4.2: Deployment view of SheAlert (p. 57)
- Fig. 4.3: Component diagram of SheAlert (p. 59)
- Fig. 4.4: Data flow diagram, Level 0 (p. 60)
- Fig. 4.5: Data flow diagram, Level 1 (p. 60)
- Fig. 4.6: Sequence diagram of the SOS flow (p. 61)
- Fig. 4.7: State diagram of the alert logic (p. 61)
- Fig. 4.8: Activity diagram of the three-tier audio cascade (p. 62)
- Fig. 4.9: Entity relationship diagram of the backend data (p. 63)
- Fig. : 4.10 Overview of the six mockup screens (p. 69)
- Fig. : 4.11 Mockups of S-1 Onboarding (left) and S-2 Dashboard (right) (p. 70)
- Fig. : 4.12 Mockups of S-3 Stage 1 prompt (left) and S-4 Stage 2 prompt (right) (p. 71)
- Fig. : 4.13 Mockups of S-5 SOS sent (left) and S-6 Settings (right) (p. 72)
- Fig. : 4.14 Navigation flow between the screens (p. 72)
- Fig. : 4.15 AI/ML development pipeline (p. 76)
- Fig. : 4.16 Architecture of the multiclass LSTM (p. 78)
- Fig. : 4.17 Architecture of the audio classifier and its training variants (p. 79)
- Fig. : 4.18 Fusion block (p. 79)
- Fig. 5.1: Inference and deployment architecture on the phone (p. 95)
- Fig. 6.1: Data provenance and evaluation path (p. 114)

## List of Tables

- Table 1.1: Intended readers of this document (p. 2)
- Table 1.2: Scope of SheAlert (p. 3)
- Table 1.3: Modules of SheAlert (p. 4)
- Table 1.4: Definitions, acronyms and abbreviations (p. 5)
- Table 1.5: Identifier prefixes used in this document (p. 7)
- Table 2.1: User classes and characteristics (p. 11)
- Table 2.2: Operating environment (p. 11)
- Table 2.3: Design and implementation constraints (p. 12)
- Table 2.4: Assumptions (p. 14)
- Table 2.5: Dependencies (p. 15)
- Table 2.6: Requirement identifying techniques (p. 16)
- Table 2.7: Review of deployed women safety applications (p. 17)
- Table 2.8: Event-response table (p. 18)
- Table 3.1: Functional requirement catalogue (p. 20)
- Table 3.2: Compact specification of the remaining functional requirements (p. 36)
- Table 3.3: Requirement changes since scope document Version 2.1 (p. 38)
- Table 3.4: Business rules (p. 47)
- Table 3.5: Non-functional requirements (p. 49)
- Table 3.6: External interfaces (p. 52)
- Table 4.1: Why an iterative and incremental process fits SheAlert (p. 54)
- Table 4.2: Decomposition of the system (p. 56)
- Table 4.3: Architecture decision records (p. 57)
- Table 4.4: Design models used (p. 58)
- Table 4.5: Data dictionary (p. 63)
- Table 4.6: Keys, constraints and indexes (p. 65)
- Table 4.7: Screen descriptions (p. 66)
- Table 4.8: Security, error handling and logging design (p. 67)
- Table 4.9: Risk register (p. 73)
- Table : 4.10 Sprint plan (p. 75)
- Table : 4.11 Specification of the two training tracks (p. 77)
- Table : 4.12 Model summary (p. 80)
- Table 5.1: Implementation status of the algorithms (p. 81)
- Table 5.2: External APIs, SDKs and tools (p. 88)
- Table 5.3: REST API of the backend (proposed) (p. 90)
- Table 5.4: Implementation status of the screens (p. 92)
- Table 5.5: Environments and operational set-up (p. 92)
- Table 5.6: Inference and deployment architecture (p. 93)
- Table 6.1: Unit test cases (p. 96)
- Table 6.2: Functional test cases (p. 100)
- Table 6.3: Business rule test cases (p. 103)
- Table 6.4: Integration test cases (p. 104)
- Table 6.5: Non-functional test cases (p. 106)
- Table 6.6: Test summary (p. 109)
- Table 6.7: Defect log (p. 109)
- Table 6.8: Traceability from objectives (p. 110)
- Table 6.9: Traceability of the functional requirements (p. 110)
- Table : 6.10 Datasets, licences and split policy (p. 114)
- Table : 6.11 Evaluation protocol and reproducibility record (p. 116)
- Table : 6.12 Evaluation results available so far (p. 117)
- Table : 6.13 Status of the objectives (p. 118)
- Table : 6.14 Limitations in plain words (p. 119)
- Table : A.1 Use case list (p. 123)
- Table : B.1 Additional glossary (p. 124)
- Table : D.1 Sample input and expected windows for UT-01 (p. 126)
- Table : D.2 Sample cases for the Tier 2 rule (p. 126)
- Table : D.3 Sample ROC data for UT-13 (p. 127)
- Table : D.4 Sample boundary cases (p. 127)
- Table : D.5 Sample alert and heatmap record (p. 127)

## Chapter 1: Introduction

### Chapter Overview

This chapter introduces SheAlert. It explains why this document exists and who should read it, what is inside and outside the project, the nine modules of the system, the terms and identifiers used in the rest of the document, and how the chapters are arranged.

### 1.1 Purpose

This document is the Software Requirements Specification (SRS) and the Software Design Specification (SDS) of SheAlert. SheAlert is an Android application that detects a dangerous situation on its own and sends an emergency alert without the user pressing any button. The full project title is “SheAlert: An Automatic Women Safety System Using Sensors, Audio, and Camera”. The project is a Final Year Project of the BS Artificial Intelligence programme at the Department of Creative Technologies, Air University, Islamabad.

Most women safety apps wait for the user to press a button, shake the phone, or hold a key [1, 2]. A person who is grabbed, or who freezes from fear, often cannot do any of these things [3, 4]. SheAlert does not wait. It reads the motion sensors and the microphone of the phone in the background, joins both signals into one threat score, and sends an SOS to the emergency contacts when the score is high and the user does not cancel in time.

The document has two halves. Chapter 1, Chapter 2 and Chapter 3 form the SRS. They say what the system must do and how well it must do it. Chapter 4, Chapter 5 and Chapter 6 form the SDS. They describe the design, the implementation and the testing. The layout follows the SRS and SDS template of the BS AI Final Year Project. The content follows the ideas of ISO/IEC/IEEE 29148 for requirements [5] and IEEE 1016 for design descriptions [6].

<!-- page 15 -->

Table 1.1 lists the readers of this document and what each reader uses it for.

**Table 1.1.** Intended readers of this document

| **Reader** | **Use of this document** |
|---|---|
| Supervisor and co-supervisor | Check the scope, the architecture and the milestones. |
| Industrial supervisor | Review the model evaluation plan, the dataset quality and the deployment readiness. |
| FYP committee and evaluators | Check that every requirement is clear, testable and traced to a design element and a test. |
| Developers (the three team members) | Build each module against its requirements and design. |
| Testers | Use the acceptance criteria in Chapter 3 and the test cases in Chapter 6. |
| Documentation writers | Reuse the text for the individual theses and the final report. |

This is Version 1.0, submitted in October 2026. Where a feature is designed but not yet built or tested, the document says so and marks it as planned. Facts that are not known yet are marked To be confirmed and collected in Appendix C. Test results appear only where the team has produced them.

### 1.2 Scope

SheAlert is an Android application that runs in the background and watches for signs of an attack. It targets three gaps in current women safety apps. First, they need a deliberate action from the user. Second, their sound models are trained on English data and do not know Urdu distress calls such as _bachao_ , _madad karo_ and _choro mujhe_ . Third, always-on monitoring can drain the battery so fast that people stop using the app. SheAlert tries to address all three on an ordinary Android phone with no extra hardware.

Table 1.2 states what is in the project, what is left out, and who benefits. It is taken from the approved scope document, Version 2.1, which is the source of truth for this document.

<!-- page 16 -->

**Table 1.2.** Scope of SheAlert

- **Item Description In scope** • An Android application (Android 10 and above) built with Flutter and a Kotlin foreground service.

- • Motion sensing at 50 Hz and a four-class LSTM classifier: Normal Activity, Fall/Collapse, Struggle/Resistance and Forced Movement.

- • An audio pipeline with a noise cancellation stage, a three-tier cascade (voice activity detection, rule-based filter, YAMNet), and YAMNet fine-tuned on an Urdu distress corpus.

- • A late-fusion engine with context-adaptive weights and a threshold chosen by ROC analysis.

- • A two-stage confirmation window (10 seconds silent, 10 seconds audible) with a PIN.

- • An optional camera person check with MobileNet SSD. • SOS delivery with GPS location, a 5-second audio clip and an optional camera snapshot, sent by Firebase Cloud Messaging with an SMS fallback, supported by a FastAPI backend.

- • Onboarding, a home geofence, three sensitivity modes, post-event feedback and an anonymous incident heatmap.

- • Deliverables: the Android app, the two TensorFlow Lite models, the planned public release of the original Urdu distress dataset under CC BY 4.0, the individual theses and this document.

- **Out of scope** • iOS support. • Web interfaces. • Server-side AI processing. All inference runs on the phone. • Real-time video streaming. • Persistent local storage of audio or video during normal monitoring. • Clinical or legal certification as a personal safety device.

- **Benefits** • Users get help sent for them when they cannot act. • Emergency contacts receive the location, a short audio clip and, when available, a camera snapshot.

- • Urdu distress speech gets coverage that English-only models do not give.

   - The Urdu assault-distress dataset is, to the knowledge of the authors, the first labelled resource of its kind and is useful to other researchers.

Work that is not listed as in scope is not part of the committed project. Ideas for later work are collected in Section 6.8.

<!-- page 17 -->

### 1.3 Modules

The system is split into nine modules, M1 to M9. The module IDs are used in the requirements, the design and the test cases. A requirement named FR- _m_ . _n_ belongs to module M _m_ . Table 1.3 gives a short description of each module and its main actor.

**Table 1.3.** Modules of SheAlert

| **ID** | **Module** | **Description** | **Primary actor** |
|---|---|---|---|
| M1 | Motion Sensor Data Pipeline | Collects accelerometer and gyroscope data at 50 Hz, cuts it into 2-second windows with 50% overlap, normalises each window and watches the sensor hardware. | Phone motion sensors; the user carrying the phone |
| M2 | Motion Threat Classification | A multiclass LSTM that gives a class probability for each window. Runs on the phone with TensorFlow Lite and has a sensor-only fallback mode. | Motion pipeline (M1); fusion engine (M5) |
| M3 | Audio Pipeline and 3-Tier VAD Cascade | Noise cancellation, a foreground service for the microphone, voice activity detection (Tier 1), a rule-based filter (Tier 2) and the trigger for YAMNet (Tier 3). Runs only outside the home geofence. | Phone microphone; the user outside the home area |
| M4 | Urdu Distress Dataset and YAMNet Classification | Builds the multi-corpus audio dataset, records the original Urdu clips, and fine-tunes YAMNet in two stages. | Volunteer speakers; the team as annotators |
| M5 | Multi-Modal Fusion Engine | Joins the motion score and the audio score with context-adaptive weights, picks the threshold by ROC analysis and adapts it per user. | Motion model (M2); audio model (M4) |
| M6 | Two-Stage Confirmation Window | A 10-second silent stage and a 10-second audible stage, with a PIN that confirms safety. | The user |
| M7 | Camera Module | An optional person check with MobileNet SSD. The SOS goes out even if the camera fails. | The user; the phone camera |
| M8 | SOS and Alert Delivery System | Packs the alert, sends it by Firebase Cloud Messaging, falls back to SMS, and relays through a FastAPI backend. | Emergency contacts |
| M9 | Flutter App, UI, Heatmap and Feedback | Onboarding, dashboard, sensitivity modes, permission health monitor, home geofence setting, post-event feedback and the incident heatmap. | The user |

Mahad Jokhio (231242) owns M1 and M2. Moaz Hassan Khan Manj (231168) owns M3,

<!-- page 18 -->

M4 and M5. Hunain Ahmed (231156) owns M6, M7, M8 and M9, and also owns the ablation study. Dataset recording and labelling, testing, final integration support and documentation are shared by all three students.

### 1.4 Definitions, Acronyms and Abbreviations

Table 1.4 explains the terms used in this document in alphabetical order. Table 1.5 explains the identifier prefixes.

**Table 1.4.** Definitions, acronyms and abbreviations

| **Term** | **Meaning** |
|---|---|
| Ablation study | An experiment that removes one part of the system at a time to measure how much that part helps. |
| API | Application Programming Interface. A defined way for one program to ask another program for something. |
| AudioSet | A large public collection of labelled sound clips from Google [7]. Only its scream subset is used here. |
| CREMA-D | Crowd-sourced Emotional Multimodal Actors Dataset [8]. English acting clips of fear and anger, used to teach general sound patterns of fear and anger. |
| Cross-validation | A way to test a model by splitting the data into folds and testing on each fold in turn. SheAlert uses 5 folds that keep subjects or speakers apart. |
| Dead man’s switch PIN | A 4-digit PIN that must be entered to confirm safety, so that an attacker cannot cancel the alert. |
| Distress phrases | The Urdu calls_bachao_(save me),_madad karo_(help me) and_choro mujhe_ (let me go). |
| ESC-50 | A public set of 50 classes of environmental sounds [9]. Used for ambient background audio. |
| F1-score | A single number from 0 to 1 that combines precision and recall of a class. |
| Fall/Collapse | Motion class for a person falling or collapsing. |
| FCM | Firebase Cloud Messaging. The push notification service used as the main SOS channel. |
| Forced Movement | Motion class for being moved against one’s will, for example walking while held or pulled. |
| Foreground service | An Android service that shows a notification and is allowed to keep running, and to use the microphone, while the app is in the background. |
| FR | Functional Requirement. |
| FusedLocationProvider-Client | The Android location service that combines GPS, Wi-Fi and mobile network signals. |
| Geofence | A virtual circle around the home location. Audio monitoring pauses inside it. |
| GPS | Global Positioning System. |

<!-- page 19 -->

| **Term** HAR | **Meaning** Human Activity Recognition. Detecting activities such as walking or sitting from sensor data. |
|---|---|
| Heatmap | A map that shows where alerts happened, with no names or device identifiers. |
| JWT | JSON Web Token. A signed token used to prove who is calling a backend endpoint. |
| Late fusion | Joining the outputs (scores) of separate models, instead of joining their raw inputs. |
| LSTM | Long Short-Term Memory. A neural network that reads data in order, such as a stream of sensor readings [10]. |
| MFCC | Mel-Frequency Cepstral Coefficients. Numbers that describe the shape of a sound. |
| MobiAct | A public dataset of smartphone motion data with falls and daily activities [11]. |
| MobileNet SSD | A small neural network that finds objects, such as a person, in a camera image [12]. |
| Noise cancellation | The step that removes steady background noise from audio before it is analysed. SheAlert uses spectral subtraction and a Wiener filter. |
| OEM | Original Equipment Manufacturer. Here, phone brands such as Xiaomi, Samsung, Oppo and Huawei. |
| OOD | Out-of-distribution. Data from a situation the model never saw in training. |
| RAVDESS | A public English acting dataset of emotional speech and song [13]. Only the angry and fearful audio is used. |
| RMS | Root mean square. A measure of how loud a signal is. |
| ROC | Receiver Operating Characteristic. A curve used to choose a decision threshold [14]. |
| SDS | Software Design Specification. |
| SEMOUR | A studio-recorded Urdu emotional speech dataset with 15,040 clips [15]. |
| Sensitivity mode | One of Safe, Standard or Aggressive. It moves the alert threshold up or down. |
| Sliding window | A short piece of a data stream that moves forward in steps. SheAlert uses 2-second windows with 50% overlap. |
| SMS | Short Message Service. Used when the push notification is not acknowledged. |
| SNR | Signal-to-noise ratio. How strong the wanted sound is compared with the noise. |
| SOS | The emergency alert sent to the contacts. |
| Spectral subtraction | A noise removal method that subtracts an estimate of the noise from the signal’s frequency content. |
| SRS | Software Requirements Specification. |
| Struggle/Resistance | Motion class for physical resistance, such as a wrist grab or a forced pull. |
| Subject-disjoint split | A split of the data in which no person appears in both training and test sets. |

<!-- page 20 -->

| **Term** | **Meaning** |
|---|---|
| TFLite | TensorFlow Lite. A format that lets a trained model run on a phone. |
| Threat score | A number from 0 to 1 that says how likely it is that the user is in danger. |
| Tonic immobility | An involuntary freeze response in extreme fear, during which a person cannot move or speak [3, 4]. |
| UCI HAR | A public smartphone activity dataset with 30 subjects [16]. |
| UniMiB SHAR | A public smartphone dataset of daily activities and falls [17]. |
| UrbanSound8K | A public set of urban sound clips [18]. Used for ambient background audio. |
| UrduSER | A public Urdu speech emotion dataset of 3,500 clips from 10 actors [19]. |
| UrduSpeech | A large public Urdu speech corpus of 156 hours [20]. A filtered subset is used. |
| VAD | Voice Activity Detection. Deciding whether a sound chunk contains a voice. |
| Wiener filter | A filter that reduces noise by weighing each frequency by how much of it is signal. |
| WISDM | A public smartphone accelerometer activity dataset [21]. |
| YAMNet | A small pretrained sound classifier from Google [22, 23]. |
| Z-score normalisation | Rescaling data to have a mean of 0 and a standard deviation of 1, using values from training. |
| ZCR | Zero-crossing rate. How often a signal crosses zero, which rises for sharp or noisy sounds. |

**Table 1.5.** Identifier prefixes used in this document

| **Prefix** | **Stands for** | **Example** |
|---|---|---|
| M | Module | M4 |
| OB | Project objective | OB-2 |
| FR | Functional requirement (module.feature) | FR-3.2 |
| NFR | Non-functional requirement | NFR-3 |
| BR | Business rule | BR-4 |
| UC | Use case | UC-5 |
| LM | System limitation from the scope document | LM-9 |
| CON, ASM, DEP | Constraint, assumption, dependency | CON-2, ASM-1, DEP-3 |
| SI, HI, CI | Software, hardware and communication interface | SI-1, HI-2, CI-1 |
| API | REST endpoint of the backend | API-4 |
| DES, ADR | Design element, architecture decision record | DES-3, ADR-2 |
| R | Project risk | R-5 |
| TC | Test case, with the types UT, FT, BT, IT and NF | FT-12 |
| To be confirmed | Information not yet known | Appendix C |

<!-- page 21 -->

### 1.5 Document Overview

Chapter 2 describes the product as a whole: where it sits, who uses it, where it runs, which limits apply, and how the requirements were found. Chapter 3 lists and specifies every requirement. It gives the functional requirements with their acceptance criteria, the use cases, the business rules, the non-functional requirements and the external interfaces.

Chapter 4 describes the design. It covers the design method, the architecture, the design models, the data design, the screens, security and error handling, the risks and the sprint plan, and the design artifacts that are specific to the AI models. Chapter 5 gives the algorithms in pseudocode, the external APIs and SDKs, the backend REST API, the user interface and the deployment, including how the models run on the phone.

Chapter 6 gives the test cases, the requirements traceability matrix, the data provenance of every dataset, and the conclusion with limitations and future work. The references follow the last chapter. The appendices hold the use case list, a glossary, the list of items to be confirmed and sample test data.

### Chapter Summary

SheAlert is a passive Android safety app that fuses motion and Urdu-aware audio to detect danger and send an SOS without user action. This document is its SRS and SDS. The scope is fixed by the scope document Version 2.1, the system has nine modules owned by three students, and every term and identifier used later is defined in this chapter.

<!-- page 22 -->

## Chapter 2: Overall Description and Requirements Elicitation

### Chapter Overview

This chapter describes SheAlert as a whole product. It shows where the product sits and what it connects to, who uses it, where it runs, which limits, assumptions and dependencies apply, and how the requirements in Chapter 3 were found.

### 2.1 Product Perspective

SheAlert is a new and self-contained Android application. It does not replace or extend an existing system. It does rely on a few outside services: the Android operating system for sensors, location and SMS, Firebase Cloud Messaging for push alerts, and a small FastAPI backend for alert forwarding and contact relay. Fig. 2.1 shows these links.

*Figure text (extracted from the diagram, layout approximate):*

```text
User Emergency contacts
Motion sensors
countdown, cancel, PIN, settings Firebase Cloud
(accelerometer,
Messaging
gyroscope)
SMS network
Microphone SheAlert (Android Sms-
Android app Manager)
modules M1 to M9
Location
(GPS, Wi-Fi, FastAPI backend
mobile network)
Camera (optional)
position relay
audio SMS fallback
motion SOS push
frame

```

**Fig. 2.1.** Context diagram of SheAlert

The main functions of the product are listed here in the order the data moves. The app reads motion and audio in the background. It turns each stream into a score. It joins the two

<!-- page 23 -->

scores into one threat score. When the threat score is high, it gives the user two short chances to cancel. It then runs an optional camera check and sends the SOS with the location, a short audio clip and, when available, a snapshot. The rest of the app handles setup, settings, feedback and the incident heatmap. Fig. 2.2 shows how the nine modules of Section 1.3 fit together.

*Figure text (extracted from the diagram, layout approximate):*

```text
M1 M2
Motion Motion
pipeline LSTM
M5 M6 M7
Fusion threat Confirmation timeout Camera
engine window check
M3 M4
Audio YAMNet, feedback alert data
cascade Urdu data
M9
Flutter app, contacts M8
SOS delivery
settings
motion
audio

```

**Fig. 2.2.** Relationship of the nine modules (dashed box is optional)

All AI inference runs on the phone. The backend does no AI work. It only forwards alerts and relays contact data. The microphone pipeline runs only when the user is outside the home geofence (FR-3.6), and the three-tier audio cascade follows the early-exit idea for deep learning on mobile devices [24].

Existing women safety apps need a deliberate action from the user [1, 2, 25]. SheAlert is different because it needs none during a crisis. Section 2.5 compares it with the deployed apps.

### 2.2 User Classes and Characteristics

Pakistan has about 241 million people [26], so the audio side of SheAlert has to understand Urdu speech, which English-only models do not. Table 2.1 lists the people who use or touch the system and what each of them needs.

<!-- page 24 -->

**Table 2.1.** User classes and characteristics

| **User class** | **Description** | **Characteristics** | **Access and privileges** |
|---|---|---|---|
| Primary user | A woman in Pakistan who carries an Android phone and installs SheAlert. | Technical skill varies. May be under stress during an alert. Speaks Urdu, English or both. Uses the app daily in the background. | Full control of her own app: contacts, PIN, sensitivity mode, home geofence, feedback and heatmap. |
| Emergency contact | A family member or friend registered by the primary user. | Low technical skill assumed. Needs a clear alert that can be read and acknowledged quickly. | Receives the alert by push or SMS and gives a one-tap acknowledgement. No access to settings. |
| Administrator | A team member who runs the backend. | Technical. Needs to inspect and relay alerts without seeing personal data in the heatmap. | Access to JWT-protected administrative endpoints of the FastAPI backend. |
| Study volunteer and annotator | A volunteer who records motion or audio data, or a team member who labels clips. | Gives written informed consent. Identified only by an anonymous numeric ID. | Provides recordings; can withdraw and have all clips deleted at any time. |

### 2.3 Operating Environment

Table 2.2 lists the hardware and software that SheAlert runs on and is built with.

**Table 2.2.** Operating environment

| **Item** | **Specification** |
|---|---|
| Target platform | Android 10 (API 29) and above. Background microphone behaviour is checked on Android 10, 12 and 14. |
| Device tiers | Budget, mid-range and flagship phones. _To be confirmed._ |
| Phone hardware | Accelerometer and gyroscope read at 50 Hz, a microphone, a location service (GPS, Wi-Fi and mobile network), and an optional camera. |
| Phone vendors | Firmware of Xiaomi (MIUI), Samsung (One UI), Oppo (ColorOS) and Huawei (EMUI), each with its own battery optimiser. |
| Network | Mobile data for push alerts and backend relay, and SMS service for the fallback. |
| App stack | Flutter 3.x with Dart for the user interface, Kotlin for the foreground service and sensor access, TensorFlow Lite 2.x for on-device inference. |
| Backend stack | FastAPI (Python, version 0.100 or later) with JWT-protected administrative endpoints, and Firebase Cloud Messaging. |
| Model development | Python 3.10 or later, TensorFlow or PyTorch 2.x, Librosa 0.10 or later, SciPy and scikit-learn for evaluation. |
| Measurement tools | Android Battery Historian for battery tests, the phyphox app for motion |
| recordings, and the SheAlert Audio Dataset Collector web app, deployed on | |
| Railway, for audio recordings. | |

### 2.4 Design and Implementation Constraints, Assumptions and Dependencies

The limitations LM-1 to LM-11 of the scope document are carried into this section, each as a constraint (CON) or an assumption (ASM). The Source column keeps the original ID so that the trace is not lost. A few extra constraints come from the platform and from the panel comments.

#### 2.4.1 Constraints

Table 2.3 lists the constraints. A constraint is a limit the design must live with.

**Table 2.3.** Design and implementation constraints

| **ID** | **Source** | **Constraint** | **Rationale** | **Impact if invalid** |
|---|---|---|---|---|
| CON-1 | LM-1 | The app runs on Android only. | Background microphone and sensor access on iOS is restricted in production. | Supporting iOS would need a new design and a new scope. |
| CON-2 | LM-2 | Background microphone behaviour differs between OEM firmwares (MIUI, One UI, ColorOS, EMUI). | Each vendor adds its own battery optimiser that may stop background services. | Monitoring may stop silently on some phones. The technical spike records workarounds, and onboarding asks the user to whitelist the app (FR-9.1). |
| CON-3 | LM-3 | The Struggle/Resistance class is recorded from campus volunteers in simulated scenarios. | Real assault data cannot be collected, and simulation is standard practice in fall detection and safety research. | Results may not carry over to real assaults or to women. Only six volunteers took part, all men, because women volunteers were hard to arrange. This is below the 15 volunteers of the plan, so the thesis narrows its claims to the recorded group, and the planned fallback applies, which raises the augmentation multiplier from 3 to 5 times. |
| CON-4 | LM-4 | The camera check is optional and never blocks the SOS. | Camera behaviour differs across phone vendors. | If problems persist, M7 moves to an optional appendix and the two-modality system becomes the main evaluated system. |
| CON-5 | LM-5 | All inference runs on the phone. No cloud AI is used. | Privacy, no need for a network during danger, and server-side AI is out of scope. | Speed depends on the phone CPU and GPU. Weak phones may miss the latency targets. |
| CON-6 | LM-6 | SheAlert is a research prototype without clinical or legal certification. | Certification is beyond the scope and resources of a Final Year Project. | The app must not be presented as a certified safety device. |
| CON-7 | LM-9 | Battery drain of continuous monitoring is expected to be higher than that of an idle app. No consumption figure is promised. | Constant CPU use, 50 Hz sensor polling, noise cancellation and periodic audio inference all use power, and the panel asked that no solution be fixed before measuring. | The final pipeline is chosen from the benchmark of three configurations on three device tiers. If all of them drain too much, the audio design must change. |
| CON-8 | LM-10 | The noise cancellation stage works best on steady noise. | Spectral subtraction and the Wiener filter assume stationary background noise. | Accuracy may fall in fast-changing places. This is checked in the out-of-distribution test. |
| CON-9 | LM-11 | SEMOUR is for non-commercial research. Its clips are not part of the public dataset release. | Licence terms of the SEMOUR corpus. | The public release could break the licence. Compliance is documented in the thesis. |
| CON-10 | FR-3.1 | The microphone service must be a foreground service of type microphone on Android 14 and above [27]. | Platform rule of Android. | Without it the system stops microphone access in the background. |
| CON-11 | Scope | No audio or video is stored on the phone during normal monitoring. The heatmap keeps only anonymous GPS points and timestamps (FR-9.6). | Privacy of the user and of people near her. | Storing more would break the privacy promise and the consent terms. |
| CON-12 | Panel 3, 4 | No F1-score or battery figure is fixed before it is measured. Both models are tested with subject-disjoint or speaker-disjoint splits. | The panel said fixed targets do not prove robustness. | Reported results would not count as evidence of robustness. |

#### 2.4.2 Assumptions

Table 2.4 lists the assumptions. An assumption is something the design takes as true without being able to guarantee it.

**Table 2.4.** Assumptions

| **ID** | **Source** | **Assumption** | **Impact if invalid** |
|---|---|---|---|
| ASM-1 | LM-7 | The location fix is good enough for an SOS in most places, because FusedLocationProviderClient combines GPS, Wi-Fi and mobile network signals. Indoor and dense-urban accuracy is limited. | Contacts receive a rough position. The audio clip and snapshot can still help them find the user. |
| ASM-2 | LM-8 | The home geofence boundary may be detected up to 60 seconds late where GPS is poor. After a sustained location failure the app assumes the user is outside and keeps monitoring. | Monitoring may start or stop a little late near home. The safe default avoids missing a real threat. |
| ASM-3 | Scope | The phone has an accelerometer, a gyroscope, a microphone and a location service. | The affected stream stops. The hardware monitors raise a flag (FR-1.5, FR-3.5) and the other stream carries on. |
| ASM-4 | FR-9.4 | The user grants the permissions the app needs and keeps them granted. | Detection or delivery stops. The permission health monitor shows a persistent red notification. |
| ASM-5 | FR-8.5 | The user registers at least one emergency contact. | No SOS can be started, so the app cannot protect the user. |
| ASM-6 | FR-8.3 | Mobile data or SMS service is available when an SOS is sent. | The SOS cannot be delivered until a network is found. |
| ASM-7 | FR-2.6 | The phone is carried on the body, in a pocket, a bag or the hand. | Motion accuracy drops. The placement study measures how much. |
| ASM-8 | FR-3.1 | The phone runs Android 10 (API 29) or later. | The foreground service and permission rules differ, so the phone is unsupported. |
| ASM-9 | FR-8.2 | Emergency contacts have a phone that can receive push notifications or SMS and will read them. | The alert is delivered but nobody acts on it. The one-tap acknowledgement shows whether it was seen. |

#### 2.4.3 Dependencies

Table 2.5 lists the outside things the project needs in order to work or to be finished.

**Table 2.5.** Dependencies

| **ID** | **Dependency** | **Needed** **by** | **Impact if unavailable** |
|---|---|---|---|
| DEP-1 | Firebase Cloud Messaging service | M8 | Push alerts fail. The SMS fallback is used after 60 seconds without an acknowledgement (FR-8.3). |
| DEP-2 | Hosting for the FastAPI backend. _To_ _be confirmed._ | M8, M9 | Alert forwarding, contact relay and heatmap data are unavailable. |
| DEP-3 | Android platform APIs: SensorManager, FusedLocationProviderClient, SmsManager, foreground services and the battery optimisation API | M1, M3, M8, M9 | The core features cannot run. |
| DEP-4 | Pretrained YAMNet from TensorFlow Hub [22] and TensorFlow Lite | M3, M4 | There is no base audio model to fine-tune or deploy. |
| DEP-5 | Public datasets with their licences: UrduSER and UrduSpeech (CC BY 4.0), SEMOUR (non-commercial research), CREMA-D (CC BY-SA 4.0), RAVDESS (CC BY-NC 4.0), AudioSet, ESC-50, UrbanSound8K, UCI HAR, WISDM, MobiAct, UniMiB SHAR | M2, M4 | Training data is missing, or licence terms are broken. |
| DEP-6 | Volunteers, their written consent and supervisor sign-off as an IRB-equivalent approval | M2, M4 | Original recordings cannot be made. The fallback is a higher augmentation multiplier and narrower claims. |
| DEP-7 | Recording and measurement tools: phyphox, the SheAlert Audio Dataset Collector web app on Railway, and Android Battery Historian | M2, M3, M4 | Data collection and the battery benchmark cannot be done. |
| DEP-8 | Test phones for the three device tiers. _To be confirmed._ | M3, M5, all | Battery and latency results cannot be reported. |
| DEP-9 | Flutter, Dart and Kotlin toolchains with Android Studio | M9, M3 | The app cannot be built. |

### 2.5 Requirement Identifying Techniques

The requirements were found with several techniques, because no single one covers a safety app. Requirements engineering texts recommend mixing sources such as documents, stakeholders and prototypes [28, 5]. Table 2.6 lists each technique, what was done, and its status. Interviews and the user study are planned, so their results are not reported here.

**Table 2.6.** Requirement identifying techniques

| **Technique** | **What was done** | **Requirements it** **produced** | **Status** |
|---|---|---|---|
| Literature review | Studied women safety apps [1, 2, 25], smartphone activity recognition [16, 21], audio event classification [23,12,24] and multimodal fusion [29, 30]. | Passive operation, multiclass motion model, three-tier cascade, late fusion. | Done |
| Competitor review | Compared four deployed apps and ML safety research (Table 2.7). | No-action detection, no city dependence, Urdu audio. | Done |
| Panel review | Four panel comments on the scope document (see the Application Evaluation and Review History). | Multiclass LSTM, larger dataset, no fixed F1 targets, battery as a measured risk. | Done |
| Interviews and questionnaire | Structured interviews and a questionnaire with 5 to 8 women from the target group, to check the confirmation window, sensitivity modes, notification format and onboarding. _To be confirmed._ | Updates to the confirmation window, modes and onboarding. | Planned |
| Prototyping | Six mockup screens: onboarding, dashboard, Stage 1 prompt, Stage 2 prompt, SOS sent and settings (see Section 4.5). | Screen content and flow of M6 and M9. | Done |
| Use case analysis | Eight use cases written for the main user goals (see Section 3.2.1). | Functional requirements and acceptance criteria. | Done |
| Event-response analysis | The app runs in the background and reacts to events, so a list of events and responses was written (Table 2.8). | Background behaviour, fallbacks and safe defaults. | Done |
| User scenario testing | 10 to 15 volunteers on campus doing daily activities and two staged threat scenarios, to measure false alarms, latency and confirmation window usability. | Validation of the whole system. | Planned |

Table 2.7 summarises the competitor review. The weaknesses come from the scope document.

**Table 2.7.** Review of deployed women safety applications

| **Application** | **Weakness** | **SheAlert’s response** |
|---|---|---|
| bSafe and Shake2Safety | The user must shake the phone or press a button. It fails when she is restrained or in shock. It shares GPS only and does not judge danger. | Passive detection with no user action at any stage. |
| Himmat Plus | Manual SOS only. Tied to the city infrastructure of Delhi Police. | On-device AI with no infrastructure dependency. Works wherever there is mobile data or SMS. |
| Watch Over Me | Uses periodic check-ins. It fails if the user cannot confirm she is safe. | Continuous passive monitoring with no check-in. |
| ResQ Pakistan | Manual activation only. No AI, and no audio or motion analysis. | Motion and audio fusion with Urdu audio support. |
| ML safety research [1, 2] | English-only audio. No Urdu assault-distress dataset was found in the databases searched for the scope document. | An original Urdu assault-distress dataset, added to three Urdu emotional speech corpora. |

Table 2.8 is the event-response table. It lists what happens in the system for each important event, and which requirement covers it.

<!-- page 31 -->

**Table 2.8.** Event-response table

| **ID** | **Event** | **System state** | **Response** | **Requirement** |
|---|---|---|---|---|
| E-1 | The phone leaves the home geofence. | Monitoring is on and audio is paused. | The audio pipeline starts and the dashboard shows Monitoring On. | FR-3.6, FR-9.7 |
| E-2 | The phone enters the home geofence. | Monitoring is on and the audio pipeline is running. | The audio pipeline pauses and the dashboard shows Paused, At Home. | FR-3.6, FR-9.7 |
| E-3 | A new 2-second motion window is ready. | Monitoring is on and the motion pipeline is running. | The window is normalised, classified, and its class scores go to the fusion engine. | FR-1.2 to FR-1.4, FR-2.2 |
| E-4 | An audio chunk contains a voice. | The audio pipeline is running and Tier 1 is active. | The chunk passes Tier 1 and goes to the Tier 2 rule check. | FR-3.2, FR-3.3 |
| E-5 | Tier 2 is satisfied. | The current chunk has passed Tier 1 and Tier 2. | YAMNet runs on the cleaned audio. | FR-3.4 |
| E-6 | The fused threat score crosses the threshold. | Monitoring is on and no countdown is running. | Stage 1, the silent countdown, starts. | FR-5.1, FR-5.3, FR-6.1 |
| E-7 | The user cancels, or enters the PIN. | A Stage 1 or Stage 2 countdown is running. | The alert is cancelled and monitoring continues. | FR-6.1 to FR-6.3 |
| E-8 | Stage 1 ends without a cancel. | The Stage 1 countdown is running. | Stage 2, the audible countdown, starts. | FR-6.2 |
| E-9 | Stage 2 ends without a cancel. | The Stage 2 countdown is running. | The optional camera check runs, then the SOS is packed and sent. The SOS goes out even if the camera fails. | FR-7.1, FR-7.3, FR-8.1 |
| E-10 | No push acknowledgement arrives within 60 seconds. | The SOS was sent by push and is waiting for an acknowledgement. | The SOS is sent again by SMS. | FR-8.3 |
| E-11 | A motion sensor fails or its API disconnects. | Monitoring is on and the motion pipeline is running. | A flag goes to the fusion engine and the audio stream carries on. | FR-1.5 |
| E-12 | Audio is lost for 5 seconds or more. | Monitoring is on and the audio pipeline is running. | A flag goes to the fusion engine and the sensor-only mode carries on. | FR-3.5, FR-2.5 |
| E-13 | A critical permission is missing. | The app comes to the foreground. | A persistent red notification is shown. | FR-9.4 |
| E-14 | The user marks an alert as true or false. | An alert has ended, cancelled or sent. | The label is stored and used to adjust the personal threshold. | FR-9.5, FR-5.4 |
| E- | The location fix | Monitoring is on and | The app assumes the user is | ASM-2 |
| 15 | fails for a long time. | location polling is active. | outside the geofence and keeps monitoring. | |
| E- | The user has no | The app is in setup | No SOS can be started. | FR-8.5 |
| 16 | registered contact. | or settings. | | |

Requirements are given one of three priorities. High means the requirement is needed for passive detection and for delivering the SOS. Medium means it is needed for a complete and usable app but not for the detection and delivery chain. Low means it is optional or adds extra evidence. The priority of each requirement is given in Section 3.1.

The requirements are validated in five ways. The supervisors review them at each milestone. Target users are asked about the mockups and the confirmation window. Every requirement has an acceptance criterion that a test can check (Chapter 3). The traceability matrix links each objective to requirements, design elements and test cases (Chapter 6). Finally, the ablation study checks whether each module earns its place in the system.

### Chapter Summary

SheAlert is a new Android product that depends on the phone sensors, Firebase, SMS and a small backend, while all AI runs on the phone. Four user classes were identified. The limitations of the scope document are now twelve constraints and nine assumptions, plus nine dependencies, each with a reason and an impact. The requirements came from literature, competitor review, panel comments, prototypes, use cases and an event-response analysis. Interviews and the user study are planned and are marked as such.

<!-- page 33 -->

## Chapter 3: Software Requirements Specification

### Chapter Overview

This chapter lists and specifies what SheAlert must do and how well. It gives the catalogue of all functional requirements, the full specification of each core requirement, eight use cases, the business rules, the non-functional requirements and the external interfaces. Each requirement has one ID that stays the same in design, code and tests. The requirement IDs FR-1.0 to FR-9.7 are the same as in the scope document, so existing traceability is kept.

### 3.1 Functional Requirement Catalogue

Table 3.1 lists all 52 functional requirements by module. Priority follows the scale in Section 2.5. Dependencies name the requirements, constraints or outside items that must be in place first.

**Table 3.1.** Functional requirement catalogue

| **FR ID** | **Feature or** **module** | **Requirement title** | **Priority** | **Dependencies** |
|---|---|---|---|---|
| FR-1.1 | M1 Motion pipeline | Collect accelerometer and gyroscope data at 50 Hz | High | None |
| FR-1.2 | M1 Motion pipeline | Cut the data into 2-second windows with 50% overlap | High | FR-1.1 |
| FR-1.3 | M1 Motion pipeline | Normalise each window with a z-score | High | FR-1.2 |
| FR-1.4 | M1 Motion pipeline | Send normalised windows to Module 2 within 20 ms | High | FR-1.3, FR-2.2 |
| FR-1.5 | M1 Motion pipeline | Monitor sensor hardware availability | Medium | FR-1.1, FR-5.1 |
| FR-2.1 | M2 Motion classification | Classify motion into four classes with a multiclass LSTM | High | FR-1.4, FR-2.8 |
| FR-2.2 | M2 Motion classification | Output a class-probability vector for each window | High | FR-2.1 |
| FR-2.3 | M2 Motion classification | Evaluate with subject-disjoint 5-fold cross-validation | High | FR-2.1 |
| FR-2.4 | M2 Motion classification | Deploy the motion model with TensorFlow Lite | High | FR-2.1 |
| FR-2.5 | M2 Motion classification | Provide a sensor-only fallback mode | Medium | FR-2.2, FR-3.5 |
| FR-2.6 | M2 Motion classification | Run the placement variability study | Low | FR-2.4 |
| FR-2.7 | M2 Motion classification | Keep the LSTM autoencoder as an ablation baseline | Medium | FR-2.1, FR-5.5 |
| FR-2.8 | M2 Motion classification | Collect Struggle/Resistance data from volunteers | High | DEP-6, DEP-7 |
| FR-3.0 | M3 Audio cascade | Apply noise cancellation before all audio tiers | High | FR-3.1 |
| FR-3.1 | M3 Audio cascade | Run audio capture as a microphone foreground service | High | CON-10 |
| FR-3.2 | M3 Audio cascade | Tier 1: detect voice with WebRTC VAD | High | FR-3.0, FR-3.1 |
| FR-3.3 | M3 Audio cascade | Tier 2: apply the rule-based acoustic filter | High | FR-3.2 |
| FR-3.4 | M3 Audio cascade | Tier 3: run YAMNet only when Tier 2 passes | High | FR-3.3, FR-4.4 |
| FR-3.5 | M3 Audio cascade | Detect microphone interruption | Medium | FR-3.1 |
| FR-3.6 | M3 Audio cascade | Run the microphone only outside the home geofence | High | FR-9.7 |
| FR-4.0 | M4 Urdu dataset and YAMNet | Integrate external public corpora | High | DEP-5 |
| FR-4.1 | M4 Urdu dataset and YAMNet | Record original Urdu audio clips | High | FR-3.0, DEP-6 |
| FR-4.2 | M4 Urdu dataset and YAMNet | Assemble the combined corpus | Medium | FR-4.0, FR-4.1 |
| FR-4.3 | M4 Urdu dataset and YAMNet | Extract MFCC and Mel-spectrogram features | High | FR-3.0 |
| FR-4.4 | M4 Urdu dataset and YAMNet | Fine-tune YAMNet in two stages | High | FR-4.2, FR-4.3 |
| FR-4.5 | M4 Urdu dataset and YAMNet | Convert to TensorFlow Lite and release the dataset | High | FR-4.4 |
| FR-5.1 | M5 Fusion engine | Fuse motion and audio scores by weighted late fusion | High | FR-2.2, FR-3.4 |
| FR-5.2 | M5 Fusion engine | Adapt the fusion weights to the acoustic context | High | FR-5.1 |
| FR-5.3 | M5 Fusion engine | Choose the threshold by ROC analysis | High | FR-5.1 |
| FR-5.4 | M5 Fusion engine | Personalise the threshold for each user | Medium | FR-5.3, FR-9.5 |
| FR-5.5 | M5 Fusion engine | Run the ablation study with four conditions | Medium | FR-3.0, FR-5.1, FR-6.1 |
| FR-6.1 | M6 Confirmation window | Stage 1: silent 10-second countdown | High | FR-5.3 |
| FR-6.2 | M6 Confirmation window | Stage 2: audible 10-second countdown | High | FR-6.1 |
| FR-6.3 | M6 Confirmation window | Require a dead man’s switch PIN to confirm safety | High | FR-6.1, FR-6.2 |
| FR-6.4 | M6 Confirmation window | Evaluate the window as a false-alarm reduction | Medium | FR-5.5 |
| FR-6.5 | M6 Confirmation window | Evaluate usability under simulated stress | Medium | FR-6.1, FR-6.2 |
| FR-7.1 | M7 Camera module | Check for a person with the camera | Low | FR-6.2 |
| FR-7.2 | M7 Camera module | Evaluate the camera as a third modality | Low | FR-7.1 |
| FR-7.3 | M7 Camera module | Send the SOS even if the camera fails | High | FR-7.1, FR-8.1 |
| FR-7.4 | M7 Camera module | Run the camera model on the phone in under 500 ms | Low | FR-7.1 |
| FR-8.1 | M8 SOS delivery | Pack the alert with GPS, audio and snapshot | High | FR-6.2, FR-7.3 |
| FR-8.2 | M8 SOS delivery | Send the SOS by Firebase Cloud Messaging | High | FR-8.1, DEP-1 |
| FR-8.3 | M8 SOS delivery | Fall back to SMS after 60 seconds | High | FR-8.2 |
| FR-8.4 | M8 SOS delivery | Provide the FastAPI backend | Medium | FR-8.2 |
| FR-8.5 | M8 SOS delivery | Block the SOS when no contact is registered | High | FR-9.1 |
| FR-9.1 | M9 Flutter app | Run a mandatory onboarding | High | None |
| FR-9.2 | M9 Flutter app | Show the main dashboard | Medium | FR-5.1, FR-9.3 |
| FR-9.3 | M9 Flutter app | Offer three sensitivity modes | Medium | FR-5.3 |
| FR-9.4 | M9 Flutter app | Monitor permission health | High | FR-9.1 |
| FR-9.5 | M9 Flutter app | Collect post-event feedback | Medium | FR-8.1 |
| FR-9.6 | M9 Flutter app | Show an anonymous incident heatmap | Low | FR-8.4 |
| FR-9.7 | M9 Flutter app | Set the home location and geofence | High | FR-9.1 |

<!-- page 36 -->

### 3.2 Functional Requirement Specification

Every functional requirement is written as “The system shall...” and has an acceptance criterion that a test can check. The core requirements of each module are given in full attribute tables below. The header row of each table carries the identifier and the title. The remaining requirements follow in a compact table (Table 3.2). The acceptance criteria also state what happens on invalid input or on an error where that matters. One requirement was changed from the scope document Version 2.1, and Table 3.3 records it.

#### Module 1: Motion Sensor Data Pipeline

| **Identifier and title** | **FR-1.1, Continuous motion data collection** |
|---|---|
| **Requirement** | The system shall collect accelerometer and gyroscope readings through SensorManager and SensorEventListener at 50 Hz while monitoring is on. |
| **Source** | Scope document, Module 1. |
| **Rationale** | The motion classifier needs a steady six-axis stream, and its windows are built on 50 Hz data. |
| **Business rule** | None |
| **Dependencies** | ASM-3, SI-1, HI-1 |
| **Priority** | High |
| **Acceptance criteria** | A logged test run shows an average of 50 samples per second for each of the two sensors. If a sensor is missing, FR-1.5 raises a flag instead of failing silently. |

| **Identifier and title** | **FR-1.2, Sliding-window segmentation** |
|---|---|
| **Requirement** | The system shall cut the sensor stream into windows of 2 seconds with 50% overlap. |
| **Source** | Scope document, Module 1. |
| **Rationale** | A short overlapping window lets the model react quickly without missing an event that falls on a window edge. |
| **Business rule** | None |
| **Dependencies** | FR-1.1 |
| **Priority** | High |
| **Acceptance criteria** | Each window holds 100 samples for each of the six axes, a new window starts every second, and two consecutive windows share 50 samples. |

<!-- page 37 -->

| **Identifier and title** | **FR-1.4, Streaming to the classifier within the latency budget** |
|---|---|
| **Requirement** | The system shall send each normalised window to Module 2 with an end-to-end pipeline latency below 20 ms per window. |
| **Source** | Scope document, Module 1. |
| **Rationale** | The motion path must not add delay to a time-critical alert. |
| **Business rule** | None |
| **Dependencies** | FR-1.3, FR-2.2, NFR-1 |
| **Priority** | High |
| **Acceptance criteria** | Timestamps taken at the sensor event and at delivery to Module 2 show a latency below 20 ms for every window in the test run. |

#### Module 2: Motion Threat Classification

| **Identifier and tit** | **i le: FR-2.1, Four-class multiclass LSTM** |
|---|---|
| **Requirement** | The system shall classify each window as Normal Activity, Fall/Collapse, Struggle/Resistance or Forced Movement with a supervised multiclass LSTM [10]. |
| **Source** | Scope document, Module 2; panel comment 1. |
| **Rationale** | An autoencoder trained only on normal activity flags many harmless movements as threats. Labelled examples of every class remove that source of false positives. |
| **Business rule** | BR-9 |
| **Dependencies** | FR-1.4, FR-2.8, DEP-5 |
| **Priority** | High |
| **Acceptance criteria** | The model returns four class probabilities for each window. Normal Activity comes from UCI HAR, WISDM and the volunteer recordings, Fall/Collapse from MobiAct and UniMiB SHAR, Struggle/Resistance from the volunteer recordings, and Forced Movement from the dynamic activities of MobiAct plus the volunteer recordings of restricted walking, direction change and constrained walking. WISDM and UniMiB SHAR hold accelerometer data only. Windows from these two datasets keep the three accelerometer channels, and the three gyroscope channels are filled with zeros after normalisation. The gyroscope channels of 10% of the other training windows are zeroed in the same way, so that the model also works from the accelerometer alone. A per-class confusion matrix is reported. |

<!-- page 38 -->

| **Identifier and title** | **FR-2.2, Class-probability output as threat score** |
|---|---|
| **Requirement** | The system shall output a softmax class-probability vector for each window and pass the highest non-Normal class probability to the fusion engine as the motion threat score on a 0 to 1 scale. |
| **Source** | Scope document, Module 2 and FR-5.1. |
| **Rationale** | The fusion engine needs one number from the motion side. |
| **Business rule** | BR-8 |
| **Dependencies** | FR-2.1, FR-5.1 |
| **Priority** | High |
| **Acceptance criteria** | For every window the four probabilities sum to 1 and the motion threat score lies between 0 and 1. |

| **Identifier and title** | **FR-2.3, Subject-disjoint evaluation** |
|---|---|
| **Requirement** | The system shall be evaluated on a subject-disjoint test set with 5-fold cross-validation stratified by subject, and the mean and standard deviation of the F1-score across folds shall be reported. |
| **Source** | Scope document, Module 2; panel comment 3. |
| **Rationale** | When one person appears in both training and test data, the score rises without proving that the model works for new people. |
| **Business rule** | BR-9 |
| **Dependencies** | FR-2.1 |
| **Priority** | High |
| **Acceptance criteria** | An automatic check shows that no subject appears in both the training and the test set of any fold. For the six volunteers the check is leave-one-subject-out: five volunteers train, the sixth tests, and this is repeated for every volunteer. The thesis reports per-class F1 as mean and standard deviation. No score target is fixed in advance. |

<!-- page 39 -->

#### Module 3: Audio Pipeline and 3-Tier VAD Cascade

| **Identifier and title** | **FR-3.0, Noise cancellation pre-processing** |
|---|---|
| **Requirement** | The system shall apply a noise cancellation stage that uses spectral subtraction with a Wiener filter to all microphone audio before voice activity detection and classification. |
| **Source** | Scope document, Module 3; panel comment 4. |
| **Rationale** | Steady noise such as traffic, air conditioning and crowd chatter hurts the audio classifier and wakes the Tier 2 filter without need. Cleaner input improves accuracy and reduces heavy inference, which helps the battery. |
| **Business rule** | None |
| **Dependencies** | FR-3.1, CON-8 |
| **Priority** | High |
| **Acceptance criteria** | Tier 1, Tier 2 and Tier 3 receive only the cleaned signal. Ablation condition (f) in FR-5.5 compares the pipeline with and without this stage. The processing time per audio frame is logged and reported. |

| **Identifier and title** | **FR-3.1, Microphone foreground service** |
|---|---|
| **Requirement** | The system shall capture audio in an Android foreground service declared with foregroundServiceType microphone. |
| **Source** | Scope document, Module 3; Android documentation [27]. |
| **Rationale** | Android 14 and above requires this service type for background microphone capture. |
| **Business rule** | None |
| **Dependencies** | CON-10, ASM-8, DEP-3 |
| **Priority** | High |
| **Acceptance criteria** | On an Android 14 phone, audio capture continues with the screen off and the app in the background, the service shows its notification, and the manifest declares the microphone type. |

| **Identifier and title** | **FR-3.2, Tier 1: voice activity detection** |
|---|---|
| **Requirement** | The system shall run WebRTC voice activity detection with an RMS energy threshold on the noise-cancelled signal and discard chunks without voice immediately. |
| **Source** | Scope document, Module 3. |
| **Rationale** | Most of the day contains no speech, and this step costs almost no battery. |
| **Business rule** | None |
| **Dependencies** | FR-3.0, FR-3.1 |
| **Priority** | High |
| **Acceptance criteria** | Chunks of silence and non-voice noise are discarded and never reach Tier 2, which is shown by the chunk counters in the log. |

<!-- page 40 -->

| **Identifier and title** | **FR-3.3, Tier 2: rule-based acoustic filter** |
|---|---|
| **Requirement** | The system shall pass a chunk to Tier 3 only when at least two of these three conditions hold on the noise-cancelled signal: RMS amplitude above 1,500, fundamental pitch above 300 Hz, and zero-crossing rate above 0.3. |
| **Source** | Scope document, Module 3, with the RMS value changed as recorded in Table 3.3. |
| **Rationale** | A cheap rule check stops most chunks before the heavy model runs. Design change: the RMS threshold was 8,000 in the scope document. In an audit of 1,306 real clips it discarded 92.0% to 95.3% of the true distress clips and all UrduSER distress clips, because the median distress RMS is 2,338. The limit was recalibrated to 1,500 with two-of-three voting. |
| **Business rule** | BR-12 |
| **Dependencies** | FR-3.2 |
| **Priority** | High |
| **Acceptance criteria** | Test clips for which only one condition holds are rejected. Clips for which two or three conditions hold are passed to Tier 3. The constants in the code are 1,500, 300 Hz and 0.3. |

| **Identifier and title** | **FR-3.4, Tier 3: YAMNet inference on demand** |
|---|---|
| **Requirement** | The system shall run YAMNet inference [22, 23] only when the Tier 2 filter is satisfied. |
| **Source** | Scope document, Module 3; early-exit design for mobile devices [24]. |
| **Rationale** | Running the neural network all the time costs too much battery. Gating it behind two cheap tiers reduces how often it runs. |
| **Business rule** | None |
| **Dependencies** | FR-3.3, FR-4.4 |
| **Priority** | High |
| **Acceptance criteria** | In a logged monitoring session every YAMNet call follows a Tier 2 pass, and the number of YAMNet calls equals the number of Tier 2 passes. The battery effect is measured in the battery benchmark (OB-5). |

| **Identifier and title** | **FR-3.5, Microphone interruption detection** |
|---|---|
| **Requirement** | The system shall raise a flag to the fusion engine when audio is lost for 5 or more consecutive seconds. |
| **Source** | Scope document, Module 3. |
| **Rationale** | A blocked or taken microphone must not look the same as a quiet street. |
| **Business rule** | None |
| **Dependencies** | FR-3.1, FR-5.1 |
| **Priority** | Medium |
| **Acceptance criteria** | Blocking audio capture for 5 seconds raises the flag. A shorter gap does not raise it. |

<!-- page 41 -->

| **Identifier and tit** | **i le: FR-3.6, Microphone only outside the home geofence** |
|---|---|
| **Requirement** | The system shall start the audio pipeline when the phone is outside the home geofence and pause it when the phone returns, polling the location with FusedLocationProviderClient at low-power priority. |
| **Source** | Scope document, Module 3. |
| **Rationale** | Listening at home is not needed for this threat model, so pausing there protects privacy and saves battery. |
| **Business rule** | BR-2, BR-14 |
| **Dependencies** | FR-9.7, SI-3 |
| **Priority** | High |
| **Acceptance criteria** | Crossing the geofence boundary starts or pauses audio within the lag allowed by NFR-8. While the phone is inside the geofence no audio is captured and the Android microphone indicator stays off. |

#### Module 4: Urdu Distress Dataset and YAMNet Classification

| **Identifier and title** | **FR-4.0, External public corpus integration** |
|---|---|
| **Requirement** | The system shall integrate three Urdu emotional speech corpora (UrduSER, UrduSpeech, SEMOUR), two cross-lingual corpora (CREMA-D, RAVDESS) and the ambient sets (AudioSet scream subset, ESC-50, UrbanSound8K), and map their labels to the classes Distress, Aggression and Normal. |
| **Source** | Scope document, Module 4; panel comment 2. |
| **Rationale** | The original recordings alone are too few and too similar. Public corpora add speakers, registers and places. |
| **Business rule** | BR-17 |
| **Dependencies** | DEP-5 |
| **Priority** | High |
| **Acceptance criteria** | Each source loads with its documented class mapping (fear to Distress, anger to Aggression, neutral to Normal). The clip count per source and class is recorded, and the licence of each source is kept with the data. |

<!-- page 42 -->

| **Identifier and tit** | **i le: FR-4.1, Original Urdu distress recordings** |
|---|---|
| **Requirement** | The system shall include 800 to 1,000 original Urdu clips of Distress, Aggression and Normal speech, recorded at 16 kHz, 16-bit mono by 20 to 30 volunteers in six real environments and passed through the noise cancellation stage. |
| **Source** | Scope document, Module 4; panel comment 2. |
| **Rationale** | No public dataset holds assault-specific Urdu distress calls (_bachao_,_madad karo_, _choro mujhe_), so the team records them. |
| **Business rule** | BR-10, BR-13, BR-16 |
| **Dependencies** | FR-3.0, DEP-6 |
| **Priority** | High |
| **Acceptance criteria** | Each volunteer gives 15 Distress, 5 Aggression and 5 Normal clips. Rejected clips are those shorter than 3 seconds, clipped, or below 10 dB SNR, and no class exceeds 40% of the original corpus. Two annotators label each clip and Cohen’s Kappa is reported with a target of 0.80 or higher. |

| **Identifier and title** | **FR-4.2, Combined corpus** |
|---|---|
| **Requirement** | The system shall assemble the public and original clips into one corpus and report the clip count per source and per class before augmentation. |
| **Source** | Scope document, Module 4. |
| **Rationale** | Diversity must come from real speakers and places, not from augmentation. |
| **Business rule** | BR-16 |
| **Dependencies** | FR-4.0, FR-4.1 |
| **Priority** | Medium |
| **Acceptance criteria** | The planned size is about 14,000 to 16,000 clips before augmentation. The corpus built so far holds 22,368 clips outside the out-of-distribution set, in five balanced folds with zero group leakage, plus a separate out-of-distribution fold of 77 clips. The breakdown by source is reported in Chapter 6. |

| **Identifier and title** | **FR-4.3, Audio features** |
|---|---|
| **Requirement** | The system shall turn the noise-cancelled 16 kHz audio into Mel features for the audio model, either with a pipeline that matches Librosa or inside the model. |
| **Source** | Scope document, Module 4. |
| **Rationale** | The phone must compute the same features as the training code, or the model sees data it was not trained on. |
| **Business rule** | None |
| **Dependencies** | FR-3.0 |
| **Priority** | High |
| **Acceptance criteria** | The end-to-end model takes raw 16 kHz audio, so the check compares the TensorFlow Lite model with the Keras model on the same clips and reports the largest difference. |

<!-- page 43 -->

| **Identifier and title** | **FR-4.4, Two-stage YAMNet fine-tuning** |
|---|---|
| **Requirement** | The system shall fine-tune YAMNet in two stages, the first on the full combined corpus and the second on the original Urdu recordings only, and evaluate each stage separately. |
| **Source** | Scope document, Module 4; panel comment 3. |
| **Rationale** | Stage 1 builds broad knowledge of fear and anger sounds. Stage 2 adapts the model to assault-specific Urdu calls. |
| **Business rule** | BR-9 |
| **Dependencies** | FR-4.2, FR-4.3 |
| **Priority** | High |
| **Acceptance criteria** | The thesis shows one result table per stage with per-class F1 as mean and standard deviation over 5 speaker-stratified folds, plus a test on one held-out acoustic environment, and reports the generalisation gap. No speaker appears in both training and test data of any fold. No score target is fixed in advance. |

| **Identifier and title** | **FR-4.5, TensorFlow Lite model and dataset release** |
|---|---|
| **Requirement** | The system shall convert the audio model to TensorFlow Lite for on-device use and release the original Urdu assault-distress recordings publicly under CC BY 4.0 when the project is complete. |
| **Source** | Scope document, Module 4. |
| **Rationale** | The model must run on the phone, and the dataset is a stated research contribution. |
| **Business rule** | BR-17 |
| **Dependencies** | FR-4.4, CON-9 |
| **Priority** | High |
| **Acceptance criteria** | audio_model.tflite loads and runs on the test phone. The release folder holds only original recordings, a data card and the licence, and holds no SEMOUR clips. |

#### Module 5: Multi-Modal Fusion Engine

| **Identifier and title** | **FR-5.1, Weighted late fusion** |
|---|---|
| **Requirement** | The system shall compute the threat score as W1 times s plus W2 times a, with W1 plus W2 equal to 1, where s is the highest non-Normal class probability of the motion model and a is the audio confidence score [29, 30]. |
| **Source** | Scope document, Module 5. |
| **Rationale** | Late fusion still works when one modality fails, for example when the microphone is covered. |
| **Business rule** | BR-8 |
| **Dependencies** | FR-2.2, FR-3.4 |
| **Priority** | High |
| **Acceptance criteria** | The threat score lies between 0 and 1. With W1 equal to 1 it equals s, and with W2 equal to 1 it equals a. |

<!-- page 44 -->

| **Identifier and title** | **FR-5.2, Context-adaptive weights** |
|---|---|
| **Requirement** | The system shall raise W1 in noisy environments and raise W2 in quiet environments. |
| **Source** | Scope document, Module 5. |
| **Rationale** | Audio is less reliable in noise, and motion is less informative when the phone is still. |
| **Business rule** | BR-8 |
| **Dependencies** | FR-5.1 |
| **Priority** | High |
| **Acceptance criteria** | In a set of noisy test clips W1 is higher than in a set of quiet clips. The code also lowers the motion weight to 0.35 while the user is running. The final weights are reported in a table. The noise level is the mean RMS level of the noise estimate made by the noise cancellation stage (FR-3.0) over the last 10 seconds. A level above a limit that is fitted on the tuning data counts as a noisy context. |

| **Identifier and title** | **FR-5.3, Threshold by ROC analysis** |
|---|---|
| **Requirement** | The system shall set the alert threshold by ROC-curve analysis [14] on a held-out evaluation set. |
| **Source** | Scope document, Module 5; objective OB-3. |
| **Rationale** | A fixed guess for the threshold would be arbitrary. The ROC curve shows the trade-off between detections and false alarms. |
| **Business rule** | BR-9 |
| **Dependencies** | FR-5.1 |
| **Priority** | High |
| **Acceptance criteria** | The threshold is stored together with its ROC figure, and the evaluation set was not used for training or weight tuning. |

| **Identifier and title** | **FR-5.4, Per-user threshold personalisation** |
|---|---|
| **Requirement** | The system shall adjust the threshold for each user after two weeks of post-event feedback, based on that user’s false-alarm history. |
| **Source** | Scope document, Module 5. |
| **Rationale** | People move and speak differently, so one threshold does not suit everyone. |
| **Business rule** | BR-15 |
| **Dependencies** | FR-5.3, FR-9.5 |
| **Priority** | Medium |
| **Acceptance criteria** | After two weeks of simulated feedback that contains false alarms the threshold of that user changes. A user with no feedback keeps the default threshold. |

<!-- page 45 -->

| **Identifier and title** | **FR-5.5, Ablation study protocol** |
|---|---|
| **Requirement** | The system shall be evaluated on one identical held-out test set under four conditions: (a) motion only, (b) audio only, (c) fusion without the confirmation window and (d) the full system with the confirmation window, with extra comparisons (e) autoencoder against multiclass LSTM and (f) pipeline without against with noise cancellation. |
| **Source** | Scope document, Module 5; objectives OB-4 and OB-7. Formal owner: Hunain Ahmed. |
| **Rationale** | Only a controlled comparison shows what each part adds. |
| **Business rule** | None |
| **Dependencies** | FR-3.0, FR-6.1, FR-2.7 |
| **Priority** | Medium |
| **Acceptance criteria** | All conditions use the same test set. Per-class F1, false-alarm rate and latency are tabulated. The relative reduction in false-alarm SOS transmissions between (c) and (d) is computed, with a target of at least 60% (OB-4). |

#### Module 6: Two-Stage Confirmation Window

| **Identifier and title** | **FR-6.1, Stage 1, silent countdown** |
|---|---|
| **Requirement** | When the threat score crosses the threshold, the system shall start a silent 10-second countdown with minimum screen brightness, soft vibration and a large PIN keypad for cancelling. |
| **Source** | Scope document, Module 6. |
| **Rationale** | A quiet first stage lets the user cancel a false alarm without alerting an attacker. |
| **Business rule** | BR-6 |
| **Dependencies** | FR-5.3 |
| **Priority** | High |
| **Acceptance criteria** | After a trigger the 10-second countdown is visible. The brightness is at its minimum, the phone vibrates softly, the PIN keypad is shown with large keys, and no sound plays. |

<!-- page 46 -->

| **Identifier and title** | **FR-6.2, Stage 2, audible countdown** |
|---|---|
| **Requirement** | When Stage 1 ends without a cancel, the system shall start an audible 10-second countdown with a loud beep, screen flash and the PIN keypad. |
| **Source** | Scope document, Module 6. |
| **Rationale** | A loud second stage warns bystanders and gives the user a last chance to stop the alert. |
| **Business rule** | BR-6 |
| **Dependencies** | FR-6.1 |
| **Priority** | High |
| **Acceptance criteria** | Stage 2 does not start if the user cancelled in Stage 1. If Stage 1 ended without a cancel, Stage 2 starts at once with beep and flash. |

| **Identifier and title** | **FR-6.3, Dead man’s switch PIN** |
|---|---|
| **Requirement** | The system shall require a 4-digit PIN, entered on the keypad of each confirmation stage, to cancel the alert, so that an attacker cannot cancel it without the PIN. |
| **Source** | Scope document, Module 6. |
| **Rationale** | If an attacker grabs the phone, one tap on a cancel button would stop the alert. A PIN prevents that. The latest mockups settle the earlier question: the PIN is always required, and the Settings screen shows PIN to cancel as Required. |
| **Business rule** | BR-5 |
| **Dependencies** | FR-6.1, FR-6.2 |
| **Priority** | High |
| **Acceptance criteria** | Entering a wrong PIN does not cancel the alert and the countdown continues. Entering the correct PIN cancels the alert and returns the app to monitoring. The PIN is created in onboarding and changed in Settings. |

**Module 7: Camera Module**

| **Identifier and title** | **FR-7.1, Optional camera person check** |
|---|---|
| **Requirement** | After both confirmation stages pass, the system shall run an optional camera check of 2 to 3 seconds that looks for a person with MobileNet SSD [12]. |
| **Source** | Scope document, Module 7. |
| **Rationale** | A third signal can raise confidence that a person is close to the user. Because the check is optional, a result of no person seen does not lower the threat score and does not stop or delay the SOS, since the person may simply be outside the camera view. |
| **Business rule** | BR-3 |
| **Dependencies** | FR-6.2 |
| **Priority** | Low |
| **Acceptance criteria** | With a working camera the check runs for 2 to 3 seconds and its result is recorded with the alert. |

<!-- page 47 -->

| **Identifier and tit** | **i le: FR-7.3, Camera fail-safe** |
|---|---|
| **Requirement** | The system shall send the SOS regardless of camera availability or hardware failure. |
| **Source** | Scope document, Module 7. |
| **Rationale** | The camera is an extra. The alert is the point of the product. |
| **Business rule** | BR-3 |
| **Dependencies** | FR-7.1, FR-8.1 |
| **Priority** | High |
| **Acceptance criteria** | With the camera permission denied, the camera in use by another app, or the camera disabled, the SOS is still sent with the location and audio clip. |

#### Module 8: SOS and Alert Delivery System

| **Identifier and title** | **FR-8.1, Alert packaging** |
|---|---|
| **Requirement** | The system shall pack the SOS with the GPS position from FusedLocationProviderClient, a 5-second audio clip from a rolling buffer and, when available, a camera snapshot. |
| **Source** | Scope document, Module 8. |
| **Rationale** | Contacts need to know where the user is and what is happening. |
| **Business rule** | BR-3 |
| **Dependencies** | FR-6.2, FR-7.3 |
| **Priority** | High |
| **Acceptance criteria** | The payload holds coordinates and a 5-second clip, and a snapshot when one was taken. The rolling buffer lives in memory only (CON-11). |

| **Identifier and title** | **FR-8.2, Primary delivery by Firebase Cloud Messaging** |
|---|---|
| **Requirement** | The system shall send the SOS to each contact by Firebase Cloud Messaging, and each contact shall be able to acknowledge it with one tap. |
| **Source** | Scope document, Module 8. |
| **Rationale** | Push delivery is fast, and an acknowledgement tells the user that someone saw the alert. |
| **Business rule** | BR-7 |
| **Dependencies** | FR-8.1, DEP-1 |
| **Priority** | High |
| **Acceptance criteria** | A contact device receives the push, and a tap on the acknowledgement changes the row Contact acknowledged on the SOS sent screen from Waiting. |

<!-- page 48 -->

| **Identifier and title** | **FR-8.3, SMS fallback** |
|---|---|
| **Requirement** | The system shall send the SOS by SMS through Android SmsManager when no Firebase acknowledgement arrives within 60 seconds. |
| **Source** | Scope document, Module 8. |
| **Rationale** | A phone without internet cannot receive a push, but it can usually receive an SMS. |
| **Business rule** | BR-7 |
| **Dependencies** | FR-8.2 |
| **Priority** | High |
| **Acceptance criteria** | With push delivery blocked in a test, the SMS is sent 60 seconds after the push. When a push is acknowledged earlier, no SMS is sent. |

| **Identifier and tit** | **i le: FR-8.5, Emergency contact guard** |
|---|---|
| **Requirement** | The system shall not allow an SOS to be started when no emergency contact is registered. |
| **Source** | Scope document, Module 8. |
| **Rationale** | An alert with nobody to receive it protects no one and would give a false feeling of safety. |
| **Business rule** | BR-1 |
| **Dependencies** | FR-9.1 |
| **Priority** | High |
| **Acceptance criteria** | With zero contacts, monitoring cannot be turned on and the user sees a message that asks her to add a contact. |

#### Module 9: Flutter App, UI, Heatmap and Feedback

| **Identifier and title** | **FR-9.1, Mandatory onboarding** |
|---|---|
| **Requirement** | The system shall run an onboarding that requires at least one emergency contact, shows the battery-optimiser whitelist prompts for MIUI, One UI, ColorOS and EMUI, and explains the microphone indicator of Android 12 and above. |
| **Source** | Scope document, Module 9. |
| **Rationale** | Without a contact, a granted permission and a whitelisted app, the passive monitoring will not work or will stop silently (CON-2). |
| **Business rule** | BR-1 |
| **Dependencies** | None |
| **Priority** | High |
| **Acceptance criteria** | The dashboard cannot be reached without one contact. Each vendor prompt appears on a phone of that vendor. The microphone indicator explanation appears on Android 12 and above. The onboarding of the mockups has four steps and also asks for a 4-digit PIN and the home location. |

<!-- page 49 -->

| **Identifier and tit** | **i le: FR-9.4, Permission health monitor** |
|---|---|
| **Requirement** | The system shall check the critical permissions on every foreground event and show a persistent red notification when any of them is missing. |
| **Source** | Scope document, Module 9. |
| **Rationale** | A revoked permission silently turns off protection, so the user must be told. |
| **Business rule** | None |
| **Dependencies** | FR-9.1, ASM-4 |
| **Priority** | High |
| **Acceptance criteria** | After the microphone permission is revoked, the red notification appears at the next foreground event and stays until the permission is granted again. |

| **Identifier and title** | **FR-9.7, Home location and geofence** |
|---|---|
| **Requirement** | The system shall let the user save a home position (live fix or manual pin) and a geofence radius of 50 to 500 m with a default of 100 m, and the dashboard shall show Monitoring On outside the geofence and Paused, At Home inside it. |
| **Source** | Scope document, Module 9. |
| **Rationale** | This is the input for FR-3.6. |
| **Business rule** | BR-11, BR-14 |
| **Dependencies** | FR-9.1, SI-3 |
| **Priority** | High |
| **Acceptance criteria** | A radius outside 50 to 500 m is rejected with a message. The default radius is 100 m. The dashboard status changes when the test phone crosses the boundary. |

Table 3.2 gives the remaining requirements in compact form.

**Table 3.2.** Compact specification of the remaining functional requirements

| **ID** | **Requirement** | **Priority** | **Dependencies** | **Acceptance criteria** |
|---|---|---|---|---|
| FR-1.3 | The system shall normalise each window with a z-score, using the mean and standard deviation computed during model training. | High | FR-1.2 | The on-device output matches the Python training pipeline on the same recording. |
| FR-1.5 | The system shall monitor sensor availability and raise a flag to the fusion engine on hardware failure or API disconnection. | Medium | FR-1.1, FR-5.1 | Disabling the sensor listener in a test build raises the flag. |
| FR-2.4 | The system shall run the motion model on the phone with TensorFlow Lite in under 30 ms per window on a mid-range Android device. | High | FR-2.1 | A benchmark on a mid-range phone shows an inference time below 30 ms. |
| FR-2.5 | The system shall keep delivering motion class scores when the audio module is interrupted or unavailable. | Medium | FR-2.2, FR-3.5 | With the microphone disabled the fusion engine still receives motion scores. |
| FR-2.6 | The system shall be tested for pocket, bag and hand placements in a controlled placement study. | Low | FR-2.4 | Multiclass accuracy for each placement is reported in the thesis. Hand recordings come from S01 to S03 and bag recordings from S04 to S06, for walking, running and stairs only, so each volunteer gives one non-pocket placement. |
| FR-2.7 | The system shall keep an LSTM autoencoder as a baseline in the ablation study only. | Medium | FR-2.1, FR-5.5 | The per-class F1 of the multiclass LSTM is compared with the anomaly-detection rate of the autoencoder. |
| FR-2.8 | The system shall be trained with Struggle/Resistance and Forced Movement data, and with Normal data, recorded by campus volunteers with the phyphox app (CSV export) after the volunteers agree to take part. | High | DEP-6, DEP-7 | Each volunteer records 24 Normal, 15 Struggle (wrist grab, pull, push or stumble) and 15 Forced Movement (restricted walking, direction change, constrained walking) recordings, which makes 324 recordings for six volunteers. Every file is named by subject, class, scenario and trial and is listed in metadata.csv. |
| FR-6.4 | The system shall treat the confirmation window as a human-in-the-loop false-alarm reduction and report its contribution in the ablation study. | Medium | FR-5.5 | The relative reduction in false-alarm SOS transmissions is reported against the target of OB-4. |
| FR-6.5 | The system shall be evaluated for usability under simulated stress with 10 to 15 volunteers. | Medium | FR-6.1, FR-6.2 | The usability results are reported in the thesis. |
| FR-7.2 | The system shall report the precision of the two-modality system against the three-modality system with the camera. | Low | FR-7.1 | A comparison table is included in the thesis. |
| FR-7.4 | The system shall run the camera model on the phone with TensorFlow Lite in under 500 ms on a mid-range Android device. | Low | FR-7.1 | A benchmark on a mid-range phone shows an inference time below 500 ms. |
| FR-8.4 | The system shall provide a FastAPI backend for alert forwarding and contact relay, with JWT-authenticated administrative endpoints. | Medium | FR-8.2 | A request to an administrative endpoint without a valid token is rejected. |
| FR-9.2 | The system shall show a dashboard with the monitoring status, the sensitivity mode, the contacts list and a Test alert flow button, and the Status tab shall show a live threat-score gauge. | Medium | FR-5.1, FR-9.3 | The dashboard shows the status card, the four tiles and the Test alert flow button. The gauge on the Status tab follows the live score. The Test alert flow button runs the two-stage prompt without sending an SOS or an SMS. |
| FR-9.3 | The system shall offer three sensitivity modes: Safe (raised threshold), Standard (validated default) and Aggressive (lowered threshold). | Medium | FR-5.3 | Switching the mode moves the threshold in the stated direction. The audio pipeline code uses 0.65 for Safe, 0.50 for Standard and 0.35 for Aggressive. |
| FR-9.5 | The system shall let the user mark each alert as true or false, and the label shall feed the threshold personalisation. | Medium | FR-8.1, FR-5.4 | An alert can be labelled and the label is stored with it. |
| FR-9.6 | The system shall show an anonymous incident heatmap built from GPS points and timestamps, with no personal data, names or device identifiers. | Low | FR-8.4 | The heatmap data holds only coordinates and timestamps. |

**Table 3.3.** Requirement changes since scope document Version 2.1

| **ID** | **Item** | **Before** | **After** | **Rationale** |
|---|---|---|---|---|
| FR-3.3 | Tier 2 RMS threshold | RMS amplitude above 8,000 | RMS amplitude above 1,500 | Recalibrated after an audit of 1,306 real clips, described under FR-3.3. |
| FR-2.8 | Motion data collection | 15 to 20 volunteers, Physics Toolbox Sensor Suite, sessions of 10 to 15 minutes | Six male volunteers, phyphox, 324 recordings over three days | Women volunteers were hard to arrange, and phyphox has a timed run. |
| FR-4.3 | Audio features | MFCC and Mel features from a pipeline that matches Librosa | The end-to-end model takes raw 16 kHz audio, and YAMNet computes its Mel patches inside the model | One model file and a simpler phone pipeline. |
| FR-6.1, FR-6.2 | Cancel control of Stage 1 and Stage 2 | A large CANCEL button | A large PIN keypad on the stage screen | The latest mockups cancel by entering the PIN directly. |
| FR-6.3 | PIN | PIN to confirm safety, with a PIN Cancel Mode switch in the first mockups | PIN always required, and Settings shows PIN to cancel as Required | The latest mockups. |
| FR-9.1 | Onboarding content | Contact registration, whitelist prompts and the microphone indicator explanation | Also PIN creation and the home location, in four steps | The latest mockups. |

#### 3.2.1 Use Case Specification

SheAlert has two kinds of actors: the primary user and the emergency contacts. Fig. 3.1 shows the eight use cases. UC-4 extends UC-3 when the fused threat score crosses the threshold, and UC-5 extends UC-4 when no cancel happens in both stages. UC-3 needs UC-1 and UC-2 to be done first, as stated in its preconditions.

<!-- page 53 -->

*Figure text (extracted from the diagram, layout approximate):*

```text
SheAlert
UC-1 Register Emergency Contacts
UC-2 Set Home Geofence
UC-8 Change Sensitivity Mode
UC-3 Monitor Passively
«extend»
Primary UC-4 Confirm Safety
user
«extend»
UC-5 Send SOS
Emergency
UC-6 Give Post-Event Feedback contact
UC-7 View Incident Heatmap

```

**Fig. 3.1.** Use case diagram of SheAlert

<!-- page 54 -->

| **UC-1: Register Em** | **ergency Contacts** |
|---|---|
| **Actors** | Primary user. |
| **Description** | The user adds at least one trusted person so that an alert has someone to go to. |
| **Trigger** | The user reaches the contacts step of onboarding, or opens the contacts list in Settings. |
| **Preconditions** | The app is installed and open. |
| **Postconditions** | Success: the contact list holds at least one contact and monitoring can be turned on. Failure: no contact is saved and monitoring stays off. |
| **Normal Flow** | 1. The user opens the contacts screen. 2. The system shows the contact list and an Add Contact button. 3. The user chooses Add Contact and enters a name and a phone number. 4. The system checks the entry. 5. The user confirms. 6. The system stores the contact and shows it in the list with the status Added. 7. The system allows monitoring to be turned on. |
| **Alternative Flows** | At step 3 the user adds more than one contact. At step 2 the user removes a contact. If the last contact is removed, the system turns monitoring off and shows a warning (BR-1). |
| **Exceptions** | The phone number is not valid: the system shows an error and saves nothing. The contact already exists: the system shows a message and saves nothing. |
| **Business Rules** | BR-1. |
| **Assumptions** | ASM-5, ASM-9. |

<!-- page 55 -->

| **UC-2: Set Home G** | **eofence** |
|---|---|
| **Actors** | Primary user; the location service of the phone. |
| **Description** | The user saves her home position and a radius so that audio monitoring pauses at home. |
| **Trigger** | The user reaches the home location step of onboarding, or opens Home Location in Settings. |
| **Preconditions** | The location permission is granted. |
| **Postconditions** | Success: the home position and radius are stored and the dashboard shows Paused, At Home inside the circle and Monitoring On outside it. Failure: the previous setting stays. |
| **Normal Flow** | 1. The user opens the Home Location setting. 2. The system offers a live location fix or a manual map pin. 3. The user chooses one. 4. The system shows the selected position with the default radius of 100 m. 5. The user changes the radius between 50 and 500 m if she wants. 6. The user saves. 7. The system stores the setting, checks the current position and updates the dashboard status. |
| **Alternative Flows** | At step 1 the user replaces an earlier home position with a new one. |
| **Exceptions** | No live fix is available: the system asks for a manual pin. The radius is outside 50 to 500 m: the system rejects it with a message. The location permission is missing: the permission health monitor shows the red notification (FR-9.4). |
| **Business Rules** | BR-11, BR-14. |
| **Assumptions** | ASM-1, ASM-2, ASM-4. |

<!-- page 56 -->

| **UC-3: Monitor Pas** | **sively** |
|---|---|
| **Actors** | Primary user (carries the phone); the motion sensors and the microphone as external elements. |
| **Description** | The app watches motion and audio in the background, scores the threat level and starts the confirmation window when the score is high. |
| **Trigger** | Monitoring is turned on. Audio starts only when the phone is outside the home geofence. |
| **Preconditions** | Onboarding is complete, at least one contact is registered, the permissions are granted and the models are loaded. |
| **Postconditions** | Success: scores are produced continuously, and UC-4 starts when the threat score crosses the threshold. Failure: monitoring stops and the dashboard shows the reason. |
| **Normal Flow** | 1. The system starts the foreground service and the motion sensors. 2. The system cuts the motion data into 2-second windows and classifies each one. 3. While the phone is outside the geofence, the system runs the audio pipeline: noise cancellation, Tier 1, Tier 2 and Tier 3. 4. The system fuses the latest motion and audio scores. 5. The system updates the threat-score gauge on the Status tab. 6. If the threat score is below the threshold, the system repeats from step 2. 7. If the threat score crosses the threshold, the system starts UC-4. |
| **Alternative Flows** | At step 3 the phone enters the geofence and audio pauses while motion continues. If audio becomes unavailable, the system continues in sensor-only mode (FR-2.5). If a motion sensor fails, the audio stream continues and a flag is raised (FR-1.5). |
| **Exceptions** | A permission is missing: the red notification is shown. Audio is lost for 5 seconds or more: a flag goes to the fusion engine. The location fix fails for a long time: the app assumes the user is outside and keeps monitoring. The phone vendor stops the service: monitoring stops until the app is opened (CON-2). |
| **Business Rules** | BR-2, BR-8, BR-12, BR-14. |
| **Assumptions** | ASM-3, ASM-4, ASM-7, ASM-8. |

<!-- page 57 -->

| **UC-4: Confirm Sa** | **i fety (Cancel with PIN)** |
|---|---|
| **Actors** | Primary user. |
| **Description** | The user gets two short chances to cancel a false alarm. An attacker cannot cancel without the PIN. |
| **Trigger** | The fused threat score crosses the threshold in UC-3. |
| **Preconditions** | Monitoring is active. |
| **Postconditions** | Success: the alert is cancelled, monitoring resumes, and the user may give feedback (UC-6). Failure: the countdowns end without a cancel and UC-5 starts. |
| **Normal Flow** | 1. The system starts Stage 1 with minimum brightness, soft vibration, a 10-second countdown and the PIN keypad. 2. The user enters the 4-digit PIN. 3. The system checks the PIN. 4. The PIN is correct: the system cancels the alert, stops the countdown and returns to monitoring. |
| **Alternative Flows** | At step 2 the user does nothing. Stage 1 ends and Stage 2 starts with a loud beep, screen flash and another 10-second countdown. The user can cancel in Stage 2 in the same way. |
| **Exceptions** | The PIN is wrong: the countdown continues and the user may try again. Both stages end without a cancel: UC-5 starts. |
| **Business Rules** | BR-5, BR-6. |
| **Assumptions** | ASM-4. |

<!-- page 58 -->

| **UC-5: Send SOS** |
|---|---|
| **Actors** | Emergency contacts; the primary user; the camera (optional); Firebase Cloud Messaging; the SMS network; the backend. |
| **Description** | After both stages pass without a cancel, the app packs the evidence and alerts the contacts. |
| **Trigger** | Stage 2 of UC-4 ends without a cancel. |
| **Preconditions** | At least one contact is registered, and both confirmation stages have passed. |
| **Postconditions** | Success: the contacts have received the alert and the screen shows SOS sent with the delivery status of the push, the location, the acknowledgement and the SMS fallback. Failure: the screen shows that the alert was not delivered. |
| **Normal Flow** | 1. The system runs the optional camera check for 2 to 3 seconds. |

2. The system packs the GPS position, a 5-second audio clip from the rolling buffer and the snapshot if one exists.

3. The system sends the push alert to each contact through Firebase Cloud Messaging.

4. Each contact receives the alert and may acknowledge it with one tap.

5. The system shows the SOS sent screen with the status of the push, the location, the acknowledgement and the SMS fallback.

| **Alternative Flows** | At step 1 the camera is not available: the system skips the check and sends without a snapshot (BR-3). At step 4 no acknowledgement arrives within 60 seconds: the system sends the alert by SMS (BR-7). |
|---|---|
| **Exceptions** | There is no mobile data and no SMS service: the alert cannot be delivered and the screen says so. No location fix is available: the alert is still sent with the audio clip and without a position. |
| **Business Rules** | BR-1, BR-3, BR-7. |
| **Assumptions** | ASM-1, ASM-6, ASM-9. |

<!-- page 59 -->

| **UC-6: Give Post-E** | **vent Feedback** |
|---|---|
| **Actors** | Primary user. |
| **Description** | After an alert, the user says whether it was real so that the app can adjust its threshold for her. |
| **Trigger** | An alert has ended, cancelled or sent, or the user opens the alert history. |
| **Preconditions** | At least one alert exists. |
| **Postconditions** | Success: the label is stored with the alert. Failure: no label is stored. |
| **Normal Flow** | 1. The system asks Was this a real alert? on the SOS sent screen. 2. The user selects Yes, real or False alarm and taps Send feedback. 3. The system stores the label with the alert. 4. The system uses the labels collected over two weeks to adjust the threshold (FR-5.4). |
| **Alternative Flows** | At step 2 the user skips the question and answers later from the alert history. |
| **Exceptions** | The label cannot be stored: the system keeps it and tries again later. |
| **Business Rules** | BR-15. |
| **Assumptions** | ASM-4. |

| **UC-7: View Incid** | **ent Heatmap** |
|---|---|
| **Actors** | Primary user; the backend. |
| **Description** | The user looks at an anonymous map of recent alert locations in her area. |
| **Trigger** | The user opens the Map tab. |
| **Preconditions** | The phone has a network connection. |
| **Postconditions** | Success: the map is shown with High, Medium and Low zones. Failure: the user sees a message that the map cannot be loaded. |
| **Normal Flow** | 1. The user opens the Map tab. 2. The system asks the backend for anonymous heatmap points. 3. The system draws the zones by intensity. 4. The system shows a note that only GPS positions and timestamps are stored. |

| **Alternative Flows** | None. |
|---|---|
| **Exceptions** | There is no network or the backend does not answer: the system shows a message and no map. |
| **Business Rules** | BR-4. |
| **Assumptions** | ASM-6. |

<!-- page 60 -->

| **UC-8: Change Sen** | **sitivity Mode** |
|---|---|
| **Actors** | Primary user. |
| **Description** | The user picks Safe, Standard or Aggressive to move the alert threshold up or down. |
| **Trigger** | The user opens Settings and selects a mode. |
| **Preconditions** | Onboarding is complete. |
| **Postconditions** | Success: the threshold of the chosen mode is active and the dashboard shows the mode. Failure: the previous mode stays. |
| **Normal Flow** | 1. The user opens Settings. 2. The system shows the three modes with the current one marked. 3. The user selects a mode. 4. The system applies the threshold of that mode at once and updates the dashboard. |
| **Alternative Flows** | At step 3 the user selects the mode that is already active and nothing changes. |
| **Exceptions** | The setting cannot be stored: the system keeps the previous mode and shows a message. |
| **Business Rules** | None. The thresholds follow FR-5.3 and FR-9.3. |
| **Assumptions** | ASM-4. |

### 3.3 Business Rules

Business rules are the policies and limits that govern how the system behaves. Each rule has an ID that the requirements and use cases refer to. Table 3.4 lists them.

**Table 3.4.** Business rules

| **BR** **ID** | **Business rule** | **Source or rationale** | **Related FR or** **UC** | **Priority** |
|---|---|---|---|---|
| BR-1 | An SOS shall not be started when no emergency contact is registered. | An alert with no receiver protects no one. | FR-8.5, FR-9.1, UC-1, UC-5 | High |
| BR-2 | The microphone pipeline shall run only while the phone is outside the home geofence. | Privacy and battery. | FR-3.6, FR-9.7, UC-3 | High |
| BR-3 | The SOS shall be sent even if the camera check fails or is not available. | The camera is optional. | FR-7.3, FR-8.1, UC-5 | High |
| BR-4 | The incident heatmap shall store only GPS points and timestamps, with no names, personal data or device identifiers. | Privacy of users. | FR-9.6, UC-7 | Medium |
| BR-5 | A 4-digit PIN shall be required to confirm safety during the confirmation window. | Stops an attacker from cancelling. | FR-6.3, UC-4 | High |
| BR-6 | The confirmation window has two stages, 10 seconds silent and then 10 seconds audible. Stage 2 starts only if Stage 1 ended without a cancel. | Gives the user two chances to cancel. | FR-6.1, FR-6.2, UC-4 | High |
| BR-7 | When a push alert is not acknowledged within 60 seconds, the SOS shall be sent by SMS. | Delivery must not depend on mobile data alone. | FR-8.2, FR-8.3, UC-5 | High |
| BR-8 | The fusion weights shall add up to 1. | Keeps the threat score between 0 and 1. | FR-2.2, FR-5.1, FR-5.2, UC-3 | High |
| BR-9 | A subject or speaker shall not appear in both the training and the test data of any fold. | Panel comment 3. Prevents inflated scores. | FR-2.1, FR-2.3, FR-4.4, FR-5.3 | High |
| BR-10 | Every volunteer shall give written informed consent before recording, shall be identified only by an anonymous numeric ID, and may withdraw and have all clips deleted at any time. | Research ethics, supervisor sign-off as IRB-equivalent. | FR-2.8, FR-4.1 | High |
| BR-11 | The geofence radius shall be between 50 and 500 m, and the default shall be 100 m. | Scope document. | FR-9.7, UC-2 | Medium |
| BR-12 | The Tier 2 filter shall pass a chunk only when at least two of its three conditions hold. | Keeps heavy inference rare. | FR-3.3, UC-3 | High |
| BR-13 | Original clips shall be rejected if they are shorter than 3 seconds, show amplitude clipping or fall below 10 dB SNR, and no class shall exceed 40% of the original corpus before augmentation. | Data quality rules of the scope document. | FR-4.1 | Medium |
| BR-14 | When the location fix fails for a long time, the app shall keep monitoring as if the user were outside the geofence. | Safety must not be lost silently (LM-8). | FR-3.6, FR-9.7, UC-2, UC-3 | High |
| BR-15 | The personal threshold shall be adjusted only after two weeks of post-event feedback. | Needs enough feedback to be meaningful. | FR-5.4, FR-9.5, UC-6 | Medium |
| BR-16 | Augmentation shall be used only to reduce overfitting and only on original clips. It does not replace speaker or environment diversity. | Panel comment 2. | FR-4.1, FR-4.2 | Medium |

<!-- page 62 -->

| **BR** | **Business rule** | **Source or rationale** | **Related FR or** | **Priority** |
|---|---|---|---|---|
| **ID** |  |  | **UC** | |
| BR- | SEMOUR clips shall not be part of the | SEMOUR is for | FR-4.0, FR-4.5 | High |
| 17 | public dataset release. | non-commercial research (CON-9). | | |

### 3.4 Non-Functional Requirements

Each non-functional requirement has a target and a verification method. Numbers come from the scope document only. Where the panel asked the team not to fix a target in advance, the row says that no target is fixed and names what is reported instead. Table 3.5 lists them.

**Table 3.5.** Non-functional requirements

| **ID** | **Requirement** | **Measurement or target** | **Verification method** |
|---|---|---|---|
| **Perfor** | **mance** | | |
| NFR-1 | The motion pipeline shall deliver each normalised window to Module 2 quickly. | Below 20 ms per window. | Timestamps at the sensor event and at delivery in an instrumented build. |
| NFR-2 | The motion model shall run inference quickly on a mid-range phone. | Below 30 ms per window. | TensorFlow Lite benchmark on a mid-range phone. |
| NFR-3 | The camera model shall run inference quickly on a mid-range phone. | Below 500 ms. | TensorFlow Lite benchmark on a mid-range phone. |
| NFR-4 | The system shall detect a staged threat and start the confirmation window within a stated time. | No fixed target. The time from the staged event to the start of the confirmation window is reported as the median and the 95th percentile. | Staged scenarios during end-to-end testing. |
| NFR-5 | Continuous monitoring shall use a battery budget that is acceptable for daily use. | No fixed target. Battery drain per hour is reported for each configuration and device tier, and the final pipeline is chosen from the results. | Android Battery Historian, three pipeline configurations, three device tiers. |
| NFR-6 | The motion model shall reach a per-class F1-score that the data supports. | No fixed target. Per-class F1 is reported as mean and standard deviation over the five folds. | 5-fold subject-disjoint cross-validation, mean and standard deviation. |

<!-- page 63 -->

| **ID** NFR-7 | **Requirement** The audio model shall reach a per-class F1-score that the data supports. | **Measurement or target** No fixed target. Per-class F1 is reported as mean and standard deviation over the five folds. | **Verification method** 5-fold speaker-stratified cross-validation, mean and standard deviation. |
|---|---|---|---|
| NFR-8 | The app shall detect a change of geofence state quickly, even where GPS is weak. | Up to 60 seconds of lag. | Walk test across the geofence boundary with a logged status. |
| NFR-9 | The confirmation window shall reduce false-alarm SOS transmissions. | At least 60% relative reduction between conditions (c) and (d). | Ablation study on the identical held-out set (FR-5.5). |
| **Reliab** | **ility** | | |
| NFR-10 | The SOS shall reach the contacts even when the push is not acknowledged. | SMS sent after 60 seconds without acknowledgement. | Test with push delivery blocked. |
| NFR-11 | The SOS shall be sent when the camera is not available. | In every test run with the camera denied, busy or disabled, the SOS is sent. | Fail-safe test runs (TC for FR-7.3). |
| NFR-12 | The system shall notice a lost microphone. | Flag raised after 5 or more consecutive seconds without audio. | Test that blocks audio capture for a shorter and a longer time. |
| NFR-13 | The system shall keep working on motion alone when audio is not available. | Class scores continue to reach the fusion engine. | Test with the microphone disabled. |
| NFR-14 | The app shall keep monitoring after a long location failure. | Active monitoring continues. | Test with location services switched off. |
| **Usabil** | **ity** | | |
| NFR-15 | The confirmation window and the onboarding shall be usable under simulated stress. | No pass mark is fixed in advance. The share of volunteers who cancel with the PIN in each stage, and the time they take, are reported. | Scenario testing with 10 to 15 volunteers. |

| **Securi** | **ty** |
|---|---|---|---|
| NFR-16 | An attacker shall not be able to cancel an alert without the PIN. | No wrong PIN cancels the alert. | Test with wrong and correct PINs in both stages. |
| NFR- | Administrative backend endpoints | Calls without a valid | API tests without a token and |
| 17 | shall accept only authenticated calls. | JWT are rejected. | with an invalid token. |
| NFR-18 | Stored data shall not identify a person. | Heatmap points hold only GPS and timestamp, and volunteer data holds only an anonymous numeric ID. | Inspection of the heatmap schema and the dataset files. |
| **Privac** | **y** |

<!-- page 64 -->

| **ID** | **Requirement** | **Measurement or target** | **Verification method** |
|---|---|---|---|
| NFR-19 | Inference shall run on the phone, and no audio or video shall leave the phone during normal monitoring. | Only the 5-second clip inside an SOS leaves the phone. | Network capture during a monitoring session. |
| NFR-20 | No audio or video shall be stored persistently during normal monitoring. | No audio or video files remain after a session. | File system inspection after a monitoring session. |
| **Maint** | **ainability** | | |
| NFR-21 | Each module shall have automated tests. | All module tests pass before each integration. | Test run logs. |
| NFR-22 | The two models shall be stored as separate named files. | motion_model.tflite and audio_model.tflite. | Inspection of the build output. |
| **Portab** | **ility and compatibility** | | |
| NFR-23 | The app shall run on Android 10, 12 and 14 on budget, mid-range and flagship phones. | Core functions work in every cell of the test matrix. | Technical spike and the device test matrix. |
| NFR-24 **Robus** | Monitoring shall continue with the screen locked on MIUI, One UI, ColorOS and EMUI phones after the whitelist prompts. **tness** | Monitoring continues on each vendor. | Device tests on one phone of each vendor. |
| NFR-25 | The audio model shall be tested on an acoustic environment it has not seen. | Generalisation gap reported, with no target fixed in advance. | Evaluation on one held-out acoustic environment. |

### 3.5 External Interface Requirements

This section says how SheAlert talks to people, software, hardware and networks.

#### User Interface Requirements

The six mockups of Section 4.5 are the latest design. They show onboarding, the dashboard, the Stage 1 and Stage 2 prompts, the SOS sent screen and the settings. Navigation uses four tabs: Home, Status, Map and Settings. The Stage 1 prompt is silent and uses an amber colour. The Stage 2 prompt uses a loud beep, a screen flash and a red colour. Both stage prompts show a ring with the seconds left and a large PIN keypad, so the user cancels by entering the PIN and no separate cancel button is needed. A persistent red notification shows when a critical permission is missing (FR-9.4), and the foreground service shows its own notification (FR-3.1).

<!-- page 65 -->

The interface is in English only in Version 1.0. An Urdu interface is left as future work.

#### Software, Hardware and Communications Interfaces

Table 3.6 lists the interfaces. SI stands for software interface, HI for hardware interface and CI for communications interface.

**Table 3.6.** External interfaces

| **ID** | **Type** | **External** **element** | **Data or interaction** | **Protocol or** **standard** | **Error handling** |
|---|---|---|---|---|---|
| SI-1 | Software | Android SensorManager and Sen-sorEventLis-tener | Accelerometer and gyroscope events at 50 Hz | Android Sensor API | A missing sensor or a lost listener raises the flag of FR-1.5. |
| SI-2 | Software | TensorFlow Lite runtime | Windows in, class probabilities out, for the motion, audio and camera models | TensorFlow Lite 2.x | A model that cannot load is logged and its module is marked unavailable. The other modality continues. |
| SI-3 | Software | FusedLocation-ProviderClient | Position fixes for the geofence and the SOS | Android location API | After a long failure the app assumes the user is outside and keeps monitoring (BR-14). |
| SI-4 | Software | Android SmsManager | SMS fallback alert | Android telephony API | A send failure is recorded and shown on the SOS screen. |
| SI-5 | Software | Android battery optimisation API | Whitelist prompt for the app | Battery Opti-misations API, API 23 and above | If the user refuses, the permission health monitor shows a warning. |
| SI-6 | Software | FastAPI backend | Alert forwarding, contact relay, heatmap points and feedback | REST over HTTPS with JSON, JWT for adminis-tration | An error from the backend never blocks the SMS fallback. |
| HI-1 | Hardware | Accelerometer and gyroscope | Motion readings at 50 Hz | Android sensor HAL | Hardware failure raises a flag to the fusion engine. |
| HI-2 | Hardware | Microphone | Audio at 16 kHz, mono | Android audio capture | Audio lost for 5 or more seconds raises a flag (FR-3.5). |
| HI-3 | Hardware | Camera | Frames for the person check and one optional snapshot | Android camera API | Any camera failure leaves the SOS unaffected (BR-3). |
| HI-4 | Hardware | Vibration motor, speaker and screen | Soft vibration and minimum brightness in Stage 1, loud beep and flash in Stage 2 | Android system services | If a component is missing the countdown still runs. |
| HI-5 | Hardware | Touchscreen | PIN keypad entry | Android input system | A wrong PIN keeps the countdown running. |
| CI-1 | Communication | Firebase Cloud Messaging | SOS push and one-tap acknowledgement | FCM over mobile data or Wi-Fi | No acknowledgement within 60 seconds triggers the SMS fallback. |
| CI-2 | Communication | SMS network | Fallback SOS text | Mobile network SMS | A failure is recorded and shown on the SOS screen. |
| CI-3 | Communication | Backend server | Alert relay and heatmap data | HTTPS with JSON and JWT | A rejected or failed call is logged and does not stop the local alert flow. |

### Chapter Summary

SheAlert has 52 functional requirements in nine modules, each with a priority and dependencies. The core ones are specified in full and the rest in a compact table. One requirement changed from the scope document: the Tier 2 RMS threshold. Eight use cases cover the user goals. Seventeen business rules and twenty-five non-functional requirements set the limits, with no fixed targets only where the panel asked the team not to fix numbers in advance. The external interfaces to Android, Firebase, SMS, the backend and the phone hardware are listed with their error handling.

<!-- page 67 -->

## Chapter 4: System Design

### Chapter Overview

This chapter turns the requirements of Chapter 3 into a design. It explains the design method and process, the architecture and the decisions behind it, the design models, the data design, the screens, the security and error handling, the risks and the sprint plan, and the design of the two AI models and their development pipeline. Where the design is not yet fixed, the open item is marked To be confirmed.

### 4.1 Design Methodology and Software Process Model

SheAlert is an event-driven system. Sensor windows, audio chunks, threat scores and button presses are events, and each module reacts to them. The design therefore uses a component-based style with event-driven interaction, and it uses data-flow views for the two AI pipelines, because they transform data step by step. A full class model is not needed for this kind of system, and the template says not to add diagrams only to complete a checklist [6].

The process is iterative and incremental, with one sprint of about one month, as in the Gantt chart of the scope document. This fits a research prototype for four reasons, given in Table 4.1. Sommerville describes incremental delivery as the usual choice when requirements and technical risks are still being learned [28].

**Table 4.1.** Why an iterative and incremental process fits SheAlert

| **Project factor** | **Effect on the process** |
|---|---|
| Targets cannot be fixed in advance (CON-7, CON-12) | Battery drain and model scores are measured first and the design follows the measurements. A technical spike comes before the architecture is frozen. |
| High-risk items (OEM microphone behaviour, | The risky work starts early, and each risk has a fallback that keeps the core system completable (Table 4.9). |
| volunteer data, camera) | |
| Three students, nine modules | Each student owns a vertical slice (M1 and M2, M3 to M5, M6 to M9) and can work in parallel. Shared milestones join the slices: score streams delivered in Month 8 and the integrated app in Month 10. |
| Fixed evaluation schedule | Evaluation, the ablation study and the user scenario test have their own sprint (Month 11) so that results exist before the thesis is written in Month 12. |

### 4.2 Architectural Design

#### 4.2.1 Architecture Style

The system is layered and event-driven, and all inference runs on the phone. Data moves upward through the layers as events: raw readings become scores, scores become a threat decision, and a decision becomes an alert. Settings and user actions move downward. This keeps the AI modules independent of the screens, and it keeps the system working when the network is down. Fig. 4.1 shows the layers. The three-tier audio cascade inside the sensing layer follows the early-exit idea for deep learning on mobile devices [24].

*Figure text (extracted from the diagram, layout approximate):*

```text
Presentation layer (M9)
Flutter app: onboarding, dashboard, settings, feedback, heatmap
countdown, cancel, PIN
Delivery (M8)
Decision layer (M6, M7) alert
alert packaging,
Confirmation window with PIN, optional camera check
push, SMS fallback
threat score
SOS
Intelligence layer (M2, M4, M5)
Motion LSTM, YAMNet classifier, fusion engine FastAPI backend
Firebase Cloud
window tensors, audio chunks Messaging
Sensing layer (M1, M3)
Motion pipeline, noise cancellation, three-tier audio cascade
raw readings
Android platform: sensors, microphone, camera, location, SMS

```

**Fig. 4.1.** Layered and event-driven architecture of SheAlert

<!-- page 69 -->

#### 4.2.2 Decomposition

Table 4.2 maps the layers to the modules and says what each component is responsible for. The links between the components are in the component diagram of Section 4.3.

**Table 4.2.** Decomposition of the system

| **Layer** | **Component** **(module)** | **Responsibility** |
|---|---|---|
| Sensing | Motion pipeline (M1) | Reads the sensors at 50 Hz, builds and normalises 2-second windows, and reports sensor failure. |
| Sensing | Audio cascade (M3) | Captures audio in a foreground service, removes noise, and runs Tier 1 and Tier 2. Runs only outside the home geofence. |
| Intelligence | Motion LSTM (M2) | Turns each window into four class probabilities and a motion threat score. |
| Intelligence | Audio classifier (M4) | Runs YAMNet with the fine-tuned head when Tier 2 passes, and produces the audio confidence score. |
| Intelligence | Fusion engine (M5) | Joins the two scores with context-adaptive weights, compares the result with the threshold of the active mode and the user, and raises the trigger. |
| Decision | Confirmation window (M6) | Runs Stage 1 and Stage 2, checks the PIN, and cancels or passes the alert on. |
| Decision | Camera check (M7) | Runs the optional person check and never blocks the alert. |
| Delivery | Alert packager and senders (M8) | Packs the position, the 5-second clip and the snapshot, sends the push, waits for the acknowledgement and falls back to SMS. |
| Presentation | Flutter app (M9) | Shows the dashboard, takes settings, contacts, home geofence and feedback, shows the heatmap, and watches the permissions. |
| Outside the phone | Backend and cloud services | Relays alerts and contacts, serves anonymous heatmap points and takes feedback. Does no AI work. |

#### 4.2.3 Deployment View

Fig. 4.2 shows where the parts run. The phone holds the app, the foreground service and the three model files. The backend, Firebase and the SMS network sit outside it. The contact’s phone only receives the alert.

The hosting of the backend is still open (DEP-2). All inference and the 5-second rolling audio buffer stay on the phone (CON-5, CON-11).

<!-- page 70 -->

*Figure text (extracted from the diagram, layout approximate):*

```text
«server»
FastAPI backend
«device»
Android phone
Flutter app (M9)
Kotlin foreground service FCM «cloud» push «device»
(M1, M3, M5, M6, M8) Firebase Cloud Messaging Contact’s phone
motion_model.tflite
audio_model.tflite
camera model (MobileNet SSD)
«network»
SMS network
HTTPS, JWT
SmsManager
SMS

```

**Fig. 4.2.** Deployment view of SheAlert

#### 4.2.4 Architecture Decision Records

Table 4.3 records the main design decisions, the options that were considered, and the

reasons.

**Table 4.3.** Architecture decision records

| **ID** | **Decision** | **Options** **considered** | **Reason** | **Consequence** |
|---|---|---|---|---|
| ADR-1 | YAMNet as the base audio model [22] | Transformer audio models such as AST and BEATs | YAMNet is small, has mature TensorFlow Lite tooling and strong public results on AudioSet [23]. The newer models are more accurate but exceed the latency and battery budget of continuous monitoring on mid-range phones. | Accuracy may be lower than the newest models. The cascade keeps the cost of calling it small. |
| ADR-2 | Late fusion of the two scores | Early fusion of raw features | Weighted late fusion works when one modality fails, for example when the microphone is covered [30, 29]. | The two models are trained and tested on their own. The weights are tuned afterwards. |
| ADR-3 | Firebase push first, SMS after 60 seconds | SMS only; push only | Push is fast and gives an acknowledgement. SMS works without mobile data. | Two delivery paths must be tested (FR-8.2, FR-8.3). |
| ADR-4 | Flutter for the app and Kotlin for the foreground service | Fully native Android; fully Flutter | Flutter speeds up the screens. Background microphone and sensor access needs native Android services (CON-10). | A bridge between Dart and Kotlin is needed. |
| ADR-5 | Three-tier audio cascade with noise cancellation in front | Always-on YAMNet; two tiers | Most audio holds no voice. Cheap filters stop it before the heavy model. Noise removal reduces false Tier 2 passes. | The benchmark compares the three configurations (OB-5). |
| ADR-6 | Multiclass LSTM for motion | LSTM autoencoder on normal activity | Panel comment 1: an autoencoder gives many false positives. Labelled classes avoid that. | Struggle and Forced Movement data must be collected from volunteers (CON-3). |
| ADR-7 | All inference on the phone | Cloud inference | Works without a network in danger, protects privacy, and server-side AI is out of scope (CON-5). | Speed depends on the phone hardware. |
| ADR-8 | Microphone gated by the home geofence | Always listening | Saves battery and protects privacy at home (BR-2). | The geofence lag of up to 60 seconds (NFR-8) must be accepted. |
| ADR-9 | Two confirmation stages with a PIN | One stage; no PIN | Two chances reduce false alarms. A PIN stops an attacker cancelling (BR-5, BR-6). | Usability under stress must be tested (FR-6.5). |

### 4.3 Design Models

Only the models that fit an event-driven, background-running system are used. The context diagram is Fig. 2.1 and the use case diagram is Fig. 3.1. A class diagram is left out on purpose, because the design is built from components and data flows. Table 4.4 lists the models that follow and the question each one answers.

**Table 4.4.** Design models used

| **Model** | **Figure** | **Question it answers** |
|---|---|---|
| Component diagram | Fig. 4.3 | Which replaceable parts exist and what interface joins them? |
| Data flow diagram, Level 0 | Fig. 4.4 | What goes in and out of the system as a whole? |
| Data flow diagram, Level 1 | Fig. 4.5 | How is the data changed inside the system? |
| Sequence diagram, SOS flow | Fig. 4.6 | In what order do the parts talk when a threat is confirmed? |
| State diagram, confirmation window | Fig. 4.7 | Which states can an alert be in and what moves it? |
| Activity diagram, audio cascade | Fig. 4.8 | How does one audio chunk travel through the three tiers? |

<!-- page 72 -->

#### 4.3.1 Component Diagram

Fig. 4.3 shows the components and the interface on each link. The names on the links are the data types that cross the interface.

*Figure text (extracted from the diagram, layout approximate):*

```text
«component» «component»
Motion WindowTensor Motion
pipeline (M1) LSTM (M2)
«component» «component» «component»
Fusion Trigger Confirmation Conf i rmed Camera
engine (M5) window (M6) check (M7)
«component» «component»
Audio AudioChunk Audio
AlertRequest
cascade (M3) classifier (M4) Mode, feedback
«component»
InsideHome «component» Alert
Flutter packager (M8)
app (M9)
«component»
Location and
geofence «component»
AlertPayload
Push, SMS and
REST clients
Contacts
Position
MotionScore
AudioScore

```

**Fig. 4.3.** Component diagram of SheAlert

#### 4.3.2 Data Flow Diagrams

Fig. 4.4 shows the system as one process with its outside partners. Fig. 4.5 opens that process into six sub-processes and two data stores, one for settings and contacts and one for alert records and feedback. The flows at the border of Level 1 match the flows of Level 0, so the two levels are balanced.

#### 4.3.3 Sequence Diagram of the SOS Flow

Fig. 4.6 shows the time order of messages from a crossed threshold to the SMS fallback. If the user cancels in either stage, the sequence ends there and monitoring resumes. The camera check is optional and its failure does not stop the sequence.

<!-- page 73 -->

*Figure text (extracted from the diagram, layout approximate):*

```text
User
settings, contacts, PIN, cancel countdown, status, result
Phone sensors,
microphone Emergency contacts
and camera
0
SheAlert
Location service Backend
motion, audio, frames SOS alert
position
alert relay, feedback
acknowledgement
heatmap points

```

**Fig. 4.4.** Data flow diagram, Level 0

*Figure text (extracted from the diagram, layout approximate):*

```text
Sensors,
microphone,
camera
Location position 1.0 Collect and
2.0 Process audio
service classify motion
mode, threshold D1 Settings, contacts,
3.0 Fuse scores
feedback
trigger
cancel, PIN, countdown 4.0 Confirm
User D2 Alert log
safety
conf i rmed alert Emergency
contacts
audio clip
frames 5.0 Verify and
Camera
deliver SOS
Backend
Location
service
contacts, mode, feedback D1 Settings, contacts,
6.0 Run the app
feedback
heatmap points
alert relay
SOS alert
acknowledgement
position
audio motion
alert record
contacts
score a score s
settings, status

```

*Figure text (extracted from the diagram, layout approximate):*

```text
Fig. 4.5. Data flow diagram, Level 1

```

<!-- page 74 -->

*Figure text (extracted from the diagram, layout approximate):*

```text
Fusion Confirmation Packager
User Camera (M7) FCM Contact SMS sender
engine (M5) window (M6) (M8)
threat above threshold
Stage 1: silent, 10 s
cancel with PIN in either stage: monitoring resumes
Stage 2: audible, 10 s
person check (optional)
result or failure
pack position, 5 s clip, snapshot
send SOS
push
acknowledgement
alt [no acknowledgement in 60 s]
send SMS
SMS

```

**Fig. 4.6.** Sequence diagram of the SOS flow

#### 4.3.4 State Diagram of the Confirmation Window

Fig. 4.7 shows the states of the alert logic. Cancelled is a short state that returns to Monitoring. After the SOS is sent, the app returns to Monitoring. This return is a design choice. The scope document does not say what follows an SOS.

*Figure text (extracted from the diagram, layout approximate):*

```text
resume Cancelled
turn on
threat above 10 s,
threshold Stage 1 no cancel Stage 2
Idle Monitoring
(silent) (audible)
turn off
10 s,
no cancel
done or
alert complete failed
SOS CameraCheck
PIN PIN

```

**Fig. 4.7.** State diagram of the alert logic

<!-- page 75 -->

#### 4.3.5 Activity Diagram of the Audio Cascade

Fig. 4.8 follows one audio chunk. Most chunks leave early at a cheap tier, so that YAMNet runs only now and then. This is the main battery measure of the audio design (ADR-5).

*Figure text (extracted from the diagram, layout approximate):*

```text
Capture audio chunk (foreground service)
Phone outside no Pause audio, keep polling location
home geofence?
yes
Noise cancellation
(spectral subtraction, Wiener filter)
Tier 1: voice no
present?
yes Discard chunk
Tier 2: at least two of no
RMS, pitch, ZCR?
yes
Tier 3: YAMNet inference
Send audio score to fusion engine

```

**Fig. 4.8.** Activity diagram of the three-tier audio cascade

### 4.4 Data Design

SheAlert keeps data in two places. The phone holds the settings, the contacts, the personal threshold, the alert log and the feedback. It also holds the rolling 5-second audio buffer, but that stays in memory and is never written to a file (CON-11). The backend holds what is needed to relay alerts and to draw the heatmap. The home position, the geofence radius and the PIN stay on the phone only, and the PIN is stored only as a salted hash. The backend

<!-- page 76 -->

uses a PostgreSQL database, because the entities in the next section are linked by foreign keys. Firebase is used only for push messages.

#### 4.4.1 Entity Relationship Diagram

Fig. 4.9 shows the backend entities. A delivery row links one alert to one contact and records the channel used. A heatmap point is an anonymised copy of the place of an alert, and it holds no key that leads back to a user (BR-4).

*Figure text (extracted from the diagram, layout approximate):*

```text
ALERT
USER alert_id (PK) FEEDBACK
user_id (FK)
user_id (PK) 1 N created_at 1 0..1 feedback_id (PK)
display_name alert_id (FK)
latitude, longitude
fcm_token label
threat_score
created_at created_at
status
media_ref
1
1
N
N
CONTACT
ALERT_DELIVERY
HEATMAP_POINT
contact_id (PK)
alert_id (FK)
user_id (FK) 1 N contact_id (FK) point_id (PK)
name latitude, longitude
channel (push or SMS)
relationship recorded_at
sent_at
phone_number (no user key)
acknowledged_at
fcm_token
anonymised copy

```

**Fig. 4.9.** Entity relationship diagram of the backend data

#### 4.4.2 Data Dictionary

Table 4.5 lists the data in alphabetical order by entity. The last entity lives only on the

phone.

**Table 4.5.** Data dictionary

| **Entity** | **Attribute** | **Type** | **Description** |
|---|---|---|---|
| alert | alert_id | UUID, PK | Identifier of one alert. |
| alert | user_id | UUID, FK | The user whose phone raised the alert. |
| alert | created_at | timestamp | Time at which the SOS was sent. |
| alert | latitude, longitude | real | Position in the SOS. |
| alert | threat_score | real, 0 to 1 | Fused threat score that triggered the alert. |
| alert | status | enum | Sent, acknowledged or failed. |
| alert | media_ref | text | Reference to the 5-second clip and the snapshot, if they are kept on the backend. Alert media is deleted after 30 days and heatmap points after 90 days. |
| alert_delivery | alert_id, contact_id | UUID, FK | Together they identify one delivery of one alert to one contact. |
| alert_delivery | channel | enum | Push or SMS. |
| alert_delivery | sent_at | timestamp | When the delivery was started. |
| alert_delivery | acknowledged_at | timestamp, null | When the contact tapped the acknowledgement. Empty if none. |
| contact | contact_id | UUID, PK | Identifier of the contact. |
| contact | user_id | UUID, FK | The user who registered the contact. |
| contact | name, relationship | text | Name as entered by the user. The relationship is optional, and the onboarding mockup does not ask for it. |
| contact | phone_number | text | Number used for the SMS fallback. |
| contact | fcm_token | text, null | Address for the push alert. |
| device_settings (phone only) | sensitivity_mode | enum | Safe, Standard or Aggressive. |
| device_settings (phone only) | pin_hash | text | Salted hash of the 4-digit PIN. Never leaves the phone. |
| device_settings (phone only) | home_latitude, home_longitude | real | Home position. Never leaves the phone. |
| device_settings (phone only) | geofence_radius_m | integer | 50 to 500, default 100. |
| device_settings (phone only) | personal_threshold | real | Threshold after personalisation (FR-5.4). |
| feedback | feedback_id | UUID, PK | Identifier of the label. |
| feedback | alert_id | UUID, FK, unique | The alert that was labelled. One label per alert. |
| feedback | label | enum | True alert or false alarm. |
| feedback | created_at | timestamp | When the label was given. |
| heatmap_point | point_id | UUID, PK | Identifier of the point. |
| heatmap_point | latitude, longitude | real | Anonymised position of an alert. |
| heatmap_point | recorded_at | timestamp | Time of the alert. No user key exists. |
| user | user_id | UUID, PK | Random identifier. It is not a phone number. |
| user | display_name | text | Name shown to contacts. |
| user | fcm_token | text | Address of the user’s own phone. |
| user | created_at | timestamp | When the account was created. |

<!-- page 78 -->

#### 4.4.3 Normalisation, Keys and Constraints

The backend tables are in third normal form. The many-to-many link between alerts and contacts has its own table. Table 4.6 lists the keys, constraints and indexes.

**Table 4.6.** Keys, constraints and indexes

| **Item** | **Rule** | **Reason** |
|---|---|---|
| Primary keys | Every entity has a UUID primary key, except alert_delivery, whose key is the pair of alert_id and contact_id. | No guessable numbers. |
| Foreign keys | contact.user_id, alert.user_id, alert_delivery.alert_id, alert_delivery.contact_id and feedback.alert_id must point to an existing row. | Referential integrity. |
| Minimum contacts | Every active user has at least one contact. The app enforces this, not the database. | BR-1. |
| Allowed values | alert.status, alert_delivery.channel, feedback.label and sensitivity_mode accept only their listed values. | Clean data for the feedback loop. |
| Geofence radius | 50 to 500 m, default 100 m. | BR-11. |
| No user key on heatmap | heatmap_point holds no user_id and no device identifier. | BR-4, NFR-18. |
| Index on alert | Index on (user_id, created_at). | Fast alert history for one user. |
| Index on heatmap | Index on (latitude, longitude). | Fast map queries for one area. |

### 4.5 Human Interface Design

The screens follow three ideas. The app must be calm to look at and readable at a glance. During an alert the screens must be simple and the keys must be large, because the user may be under stress. Nothing on a screen may need a sound or a long text to be understood. The mockups are the latest design and replace the wireframes of the scope document. They show six screens: onboarding, the dashboard, the Stage 1 and Stage 2 prompts, the SOS sent screen and the settings. The Map tab (the heatmap) and the Status tab have no mockup yet. The Login, Signup, Forgot Password and About screens are left out, as the FYP template allows.

Fig. 4.10 gives an overview of all six screens. Fig. 4.11, Fig. 4.12 and Fig. 4.13 show

<!-- page 79 -->

them at a larger size. Table 4.7 describes each screen, and Fig. 4.14 shows how the user moves between them.

**Table 4.7.** Screen descriptions

| **Screen** | **User or** **role** | **Purpose** | **Main objects and actions** | **Related FR or** **UC** |
|---|---|---|---|---|
| S-1 Onboarding | Primary user | Set the app up once, one task per step. | Title Welcome to SheAlert with a four-step progress bar (Step 2 of 4 is shown). The text Add at least one contact, fields for name and phone number, the Add contact button, a checklist with Contact 1 Added, Create 4-digit PIN and Home location, and the Continue button. Step 1 is not shown in the mockup. It is the welcome step, which explains what SheAlert does and asks for the microphone, location, motion sensor and notification permissions. | FR-9.1, FR-9.7, FR-6.3, FR-8.5, UC-1, UC-2 |
| S-2 Dashboard | Primary user | See the monitoring status at a glance. | A status card with Monitoring is ON and Motion and audio protection active. Four tiles for Sensitivity (Standard), Location (Good), Microphone (Allowed) and Motion sensors (Active). A geofence card with At home, Relaxed and Audio paused. The Test alert flow button, a bell icon and the tab bar. | FR-9.2, FR-3.6, FR-9.7, UC-3 |
| S-3 Stage 1 prompt | Primary user | Give a quiet chance to cancel. | Header Stage 1 of 2, Silent, and the question Are you safe? A ring with 10 seconds to cancel. The labels No sound and Soft vibration. The text Enter your 4-digit PIN to cancel, four PIN dots and a large keypad with the keys 0 to 9 and a delete key. | FR-6.1, FR-6.3, UC-4 |
| S-4 Stage 2 prompt | Primary user | Give a final warning. | The same layout in red: Stage 2 of 2, Alarm sounding. A ring with 10 seconds before the SOS is sent. The labels Loud beep and Screen flash. The text Enter your 4-digit PIN now to cancel, with a note that the contacts are alerted when time runs out, and the keypad. | FR-6.2, FR-6.3, UC-4 |
| S-5 SOS sent | Primary user | Show that the alert went out and ask for feedback. | Header SOS sent with the time and Contacts notified. Rows for Push notification (Delivered), Location shared (Yes), Contact acknowledged (Waiting) and SMS fallback (sent only if no reply, in 60 s). The question Was this a real alert? with Yes, real and False alarm, and the buttons Send feedback and Done. | FR-8.1 to FR-8.3, FR-9.5, UC-5, UC-6 |
| S-6 Settings | Primary user | Change the mode, the home area, the contacts and the PIN. | Sensitivity mode Safe, Standard or Aggressive with a short explanation. Home geofence with a map preview and a slider from 50 m to 500 m (100 m shown). Emergency contacts with their number, Change PIN, and PIN to cancel marked Required. | FR-9.3, FR-9.7, FR-6.3, UC-1, UC-2, UC-8 |
| S-7 Incident heatmap (Map tab, no mockup yet) | Primary user | Show anonymous risk zones. | A map with High, Medium and Low zones, a legend and a note that only GPS and timestamps are stored. | FR-9.6, UC-7 |
| S-8 Permission warning (no mockup yet) | Primary user | Warn that protection is off. | A persistent red notification that names the missing permission. | FR-9.4 |

The tab bar has four tabs: Home, Status, Map and Settings. No mockup exists for the Status tab yet. It shows the live threat-score gauge, the state of the motion, audio, location and camera modules, and the latest logged scores. Three points of the latest mockups differ from the scope document. The dashboard shows a status card and four tiles and no threat-score gauge, so FR-9.2 places the gauge on the Status tab. The Settings screen has no switches for the motion and audio modules. The dashboard has a Test alert flow button, which FR-9.2 now covers.

### 4.6 Security, Error Handling and Logging Design

Table 4.8 lists the threats and failures the design has to handle, the control for each, and what is logged. The last column links each row to the requirement it protects.

**Table 4.8.** Security, error handling and logging design

| **ID** | **Threat or failure** | **Control** | **Logged event** | **Related** **requirement** |
|---|---|---|---|---|
| DES-1 | An attacker tries to cancel the alert. | The PIN is required. A wrong PIN does not cancel and the countdown goes on. The PIN is stored only as a salted hash. | Failed cancel attempt, without the PIN. | FR-6.3, NFR-16 |
| DES-2 | Unauthorised use of the backend. | Administrative endpoints check a JWT and reject calls without a valid one. | Rejected request, without the token. | FR-8.4, NFR-17 |
| DES-3 | Personal data leaks through the heatmap or the dataset. | The heatmap keeps only GPS and timestamp. Volunteers have an anonymous numeric ID. | Heatmap write. | BR-4, BR-10, NFR-18 |
| DES-4 | Audio or video leaves the phone or is stored. | All inference runs on the phone. The rolling buffer lives in memory. Only the 5-second clip inside an SOS is sent. | None. Raw audio is never logged. | NFR-19, NFR-20, CON-11 |
| DES-5 | The microphone is lost. | Loss of 5 seconds or more raises a flag. The motion stream carries on. | Microphone lost and restored. | FR-3.5, FR-2.5 |
| DES-6 | A motion sensor fails. | A flag goes to the fusion engine. The audio stream carries on. | Sensor failure. | FR-1.5 |
| DES-7 | The push alert is not acknowledged. | After 60 seconds the SOS is sent by SMS. | Push sent, SMS sent. | FR-8.3, NFR-10 |
| DES-8 | The camera fails. | The check is skipped and the SOS is sent. | Camera error. | FR-7.3, NFR-11 |
| DES-9 | The location fix fails for a long time. | The app assumes the user is outside and keeps monitoring. | Location failure. | BR-14, NFR-14 |
| DES-10 | A permission is revoked. | A persistent red notification is shown. | Permission state change. | FR-9.4 |
| DES-11 | A model file cannot be loaded. | The module is marked unavailable and the other modality carries on. | Model load error. | SI-2 |
| DES-12 | The phone vendor stops the background service. | The foreground service, the whitelist prompts and a check of service restarts at app start. | Service restart. | CON-2, NFR-24 |
| DES-13 | The user types an invalid value. | Phone number and geofence radius are checked, and nothing is saved on error. | Validation error, without the value. | UC-1, UC-2, BR-11 |
| DES-14 | The user has no contact. | Monitoring cannot be turned on. | Blocked start. | BR-1 |

Logs stay on the phone and are never uploaded. They use four levels: error, warning, information and debug. The PIN, the push tokens, raw audio and snapshots are never written to a log. Logs are deleted after 14 days.

<!-- page 82 -->

*Figure text (extracted from the diagram, layout approximate):*

```text
) stesier sn 5 Ri
Welcome to SheAlert SheAlert Are you safe?
s i]
4+ Ada contact oe
° &
1 2 3
Y Contact! ‘Added Allowed Active
4 5 6
© Home ecotion Perey 7 8 9
oO @
e e o
onboarding Dashboard stage prompt
Arerae youoo safe? BD SOS425. comacssent noted Settingsa
Q Push notification Delivered Sensitivity mode
© tccction shoved rr
Sine © comtactacknowledged Waiting vom gectance oem
==> Gas=) B sMsfonbace ingore oe,
conta Dy
vou cons ore oted whanron ime enne Ut wethis areal clert? Oo.:
1 2 3 A emergency contacts 2
4 5 6 & ChangePin
© Pmtoconce scutes
7 8 9
oO a
bone a + a 2
stage 2° prompt sos° sent settings°

```

**Fig. 4.10.** Overview of the six mockup screens

<!-- page 83 -->

*Figure text (extracted from the diagram, layout approximate):*

```text
14:35 ull 56 7
© Shealert
Welcome to SheAlert
Step 2 of 4- Emergency contacts
o) Addatleastone contact
™™ they will be alerted if you do not cancel an
S08.
Ayesha Khan
& Phone number
+ Add contact
Y Contact! Added
fa) Create 4-digit PIN Next step
© Home location Next step.

```

*Figure text (extracted from the diagram, layout approximate):*

```text
14:35 all 56 7
PASSIVE PROTECTION
SheAlert =
fo)
© Monitoring is ON
Motion and audio protection active
3 iC}
Sensitivity Location
Standard Good
y §
Microphone Motion sensors
Allowed Active
ray AtRelaxed home (geofence) Audio paused
D> Test alert flow
Home status Map settings

```

**Fig. 4.11.** Mockups of S-1 Onboarding (left) and S-2 Dashboard (right)

<!-- page 84 -->

*Figure text (extracted from the diagram, layout approximate):*

```text
14:35 all 56 =»
STAGE 1 OF 2- SILENT
Are you safe?
seconds to
cancel
x No sound 10! Soft vibration
Enter your 4-digit PIN to cancel.
No sound is played in this stage.
ee
5 6
7 8 9
ie} a

```

*Figure text (extracted from the diagram, layout approximate):*

```text
14:35 all 56 >
STAGE
2 OF2 ALARM SOUNDING
Are you safe?
seconds before
‘SOS is sent
@ Loud beep QQ Screen flash
Enter your 4-digit PIN now to cancel.
Your contacts are alerted when time runs out.
23
4 5 6
7 8 9
ie) a

```

**Fig. 4.12.** Mockups of S-3 Stage 1 prompt (left) and S-4 Stage 2 prompt (right)

<!-- page 85 -->

*Figure text (extracted from the diagram, layout approximate):*

```text
14:35 wll 56 =)
q SOSsent
14:35 - Contacts notified
Q Push notification Delivered
© location shared Yes
© Contact acknowledged Waiting
A SMS fallback In60s
Sent only if no reply
Was this a real alert?
Your answer helps improve detection.
Yes, real False alarm
Send feedback
Done

```

*Figure text (extracted from the diagram, layout approximate):*

```text
14:35 wil 56 oy
Settings
Sensitivity, home and contacts
Sensitivity mode
safe Standard Aggressive
Balanced threshold. Recommended for daily us¢
Home geofence 100m
a
“ a
ie }
re)
som toom soo m
2 Emergency contacts 2>
Q Change PIN >
O  PiNtocancel Required
ft ~ iit} 3
Home status Map settings

```

**Fig. 4.13.** Mockups of S-5 SOS sent (left) and S-6 Settings (right)

*Figure text (extracted from the diagram, layout approximate):*

```text
S-7
Status tab S-6
Heatmap
(not designed) Settings
(Map tab)
\
.
ne’ v ; threat — S-3 — 10 s, a S-4 10 s,
S-1 done S-2 above threshold Stage 1 no PIN Stage 2 no PIN S-5
Onboarding Dashboard SOS sent
prompt prompt
correct PIN
correct PIN
Done

```

**Fig. 4.14.** Navigation flow between the screens

<!-- page 86 -->

### 4.7 Risk Analysis and Sprint Plan

Table 4.9 lists the main project risks. Probability and impact are planning estimates made by the team, and they are reviewed in each sprint. The mitigation says what is done to lower the risk, and the contingency says what happens if it still occurs.

**Table 4.9.** Risk register

| **ID** | **Risk** | **Prob.** | **Impact** | **Mitigation** | **Contingency** | **Owner** |
|---|---|---|---|---|---|---|
| R-1 | Battery drain is too high (CON-7). | High | High | Three-tier cascade, noise cancellation, geofence gating, and the benchmark of three configurations on three device tiers. | Choose another configuration or revise the audio design. | Moaz |
| R-2 | The phone vendor stops the background service or microphone (CON-2). | High | High | Foreground service, whitelist prompts, the technical spike on Android 10, 12 and 14, and the permission monitor. | Document the device-specific workaround or the limit. | Moaz, Hunain |
| R-3 | Fewer volunteers join than planned (CON-3). This happened: six volunteers, all men. | Medium | High | Public datasets are downloaded as a buffer. | Raise the augmentation multiplier from 3 to 5 times and narrow the claims. | All |
| R-4 | Simulated struggle data does not match real assaults (CON-3). | High | Medium | Placement study, honest limits in the thesis. | Report the limit and avoid claims about real assaults. | Mahad |
| R-5 | The audio model is weak on Distress or on unseen places. The frozen baseline gave a macro-F1 of 75.38% with a standard deviation of 1.38% and a Distress recall of 66.18%, and end-to-end fine-tuning did worse on the one fold tested. | High | High | Keep the frozen baseline as the reference, tune Stage 2 and re-train, and test on the held-out environment. | Report the baseline honestly and state the gap. | Moaz |
| R-6 | Too many false alarms make users switch the app off. | Medium | High | Multiclass LSTM, fusion, confirmation window and personal threshold. | Use the Safe mode as default and retune the threshold. | Hunain, Moaz |
| R-7 | The camera does not work on some phones (CON-4). | Medium | Low | The camera is optional and fail-safe. | Move M7 to an appendix. | Hunain |
| R-8 | Integration of nine modules by three students slips. | Medium | High | Vertical slices, early score-stream milestone in Month 8. | Finish the core chain first (M1 to M6, M8). | Hunain |
| R-9 | A consent or privacy breach in recordings. | Low | High | Written consent, anonymous IDs, supervisor sign-off and deletion on request. | Delete the affected data. | All |
| R-10 | SEMOUR licence is broken by the dataset release (CON-9). | Low | Medium | SEMOUR clips are not released. | Remove any affected item. | Moaz |
| R-11 | Firebase or the backend is down. | Low | Medium | SMS fallback after 60 seconds. | Send by SMS only. | Hunain |
| R-12 | The confirmation window is hard to use under stress. | Medium | High | Large PIN keys, interviews and scenario testing with 10 to 15 volunteers. | Change the layout and the stage lengths. | Hunain |

Table 4.10 gives the sprint plan. It follows the eight phases of the Gantt chart in the scope document. The Gantt chart lists the battery benchmark in Month 11. The scope text also names an earlier benchmark. Both are kept: the earlier one compares the three candidate configurations, and the Month 11 one measures the finished system. _To be confirmed._

**Table 4.10.** Sprint plan

| **Phase** | **Months** | **Objectives** | **Modules** | **Deliverables** | **Milestone** |
|---|---|---|---|---|---|
| P1 | 1 | Literature review, architecture, tools, and the microphone and battery spike. | All, M3 (Moaz) | Spike report, frozen architecture, environment. | Microphone spike on Android 10, 12, 14 |
| P2 | 2 to 3 | Prepare the motion data, record Urdu audio, build the augmentation pipeline for the original clips, record volunteer motion data. | M2, M4 | Cleaned datasets, original recordings. | |
| P3 | 4 to 6 | Train and evaluate the multiclass LSTM and the YAMNet models. | M2, M4 | Trained models with cross-validation results. | Module evaluation done (Month 6) |
| P4 | 7 to 8 | Convert models to TensorFlow Lite, build the Android sensor pipeline and the audio cascade. | M1, M2, M3, M4 | Models on the phone, working pipelines. | Score streams delivered (Month 8) |
| P5 | 9 | Fusion engine, adaptive weights, ROC threshold, confirmation window with PIN, camera module. | M5, M6, M7 | Fusion and alert logic. | |
| P6 | 10 | Integrate all modules into the Flutter app, SOS delivery and backend, feedback, heatmap and onboarding. | M6 to M9 | Working app. | End-to-end smoke test |
| P7 | 11 | End-to-end tests, ablation study, final battery benchmark, placement study and user scenario test. | All | Evaluation results. | |
| P8 | 12 | Theses, project report, demo and defence. | All | Theses, report and demo. | Final defence |

### 4.8 AI/ML-Specific Design Artifacts

SheAlert uses two models that the team trains (a motion model and an audio model), one pretrained detector, and a fusion step that is tuned and not trained. This section describes how the models are built and what they look like.

#### 4.8.1 AI/ML Development Pipeline

Fig. 4.15 shows the pipeline for both tracks, from data to the phone. Table 4.11 gives the details of each track.

*Figure text (extracted from the diagram, layout approximate):*

```text
Motion data Train
Preprocess Split
4 public multiclass Evaluate Export
datasets and 2 s windows, subject- LSTM; per-class F1, TensorFlow
volunteer 50% overlap, disjoint, baseline: mean and SD Lite
z-score 5 folds
clips autoencoder
Preprocess Split Train
Audio data
noise speaker- frozen Evaluate Export
8 public
cancellation, stratified baseline, per-class F1, TensorFlow
corpora and
16 kHz, label 5 folds, Stage 1, OOD gap Lite
original clips
mapping OOD fold Stage 2
scores for tuning
Fusion tuning
Deploy in the app
weights and ROC
FR-3.4, FR-5.1
threshold, held-out set

```

**Fig. 4.15.** AI/ML development pipeline

<!-- page 90 -->

**Table 4.11.** Specification of the two training tracks

| **Aspect** | **Motion track (M1, M2)** | **Audio track (M3, M4)** |
|---|---|---|
| Data sources | UCI HAR [16], WISDM [21], MobiAct [11], UniMiB SHAR [17], and original volunteer recordings. | UrduSER [19], UrduSpeech [20], SEMOUR [15], CREMA-D [8], RAVDESS [13], AudioSet scream subset [7], ESC-50 [9], UrbanSound8K [18], and original Urdu recordings. |
| Planned volume | UCI HAR has 30 subjects, MobiAct has 66 subjects, UniMiB SHAR has 11,771 samples from 30 subjects, and six male volunteers give the Normal, Struggle/Resistance and Forced Movement recordings (324 planned), instead of the 15 to 20 volunteers of the plan. | About 14,000 to 16,000 clips before augmentation, with 800 to 1,000 original clips from 20 to 30 volunteers. |
| Preprocessing | Windows of 2 seconds with 50% overlap, 100 samples by 6 axes, and a z-score with values from training. | Noise cancellation, 16 kHz mono, and mapping of source labels to Distress, Aggression and Normal. Augmentation is used for regularisation on original clips only. |
| Split strategy | Subject-disjoint test set and 5-fold cross-validation stratified by subject. | Five speaker-stratified folds and one extra fold from an acoustic environment never seen in training. |
| Baseline | LSTM autoencoder on normal activity, kept for the ablation study only. | YAMNet with frozen weights and a small classification head on its embeddings. |
| Proposed model | Supervised multiclass LSTM with four output classes. | YAMNet fine-tuned in two stages: Stage 1 on the whole corpus and Stage 2 on the original Urdu recordings. |
| Training environment | Python 3.10 or later with TensorFlow or PyTorch. _To be confirmed._ | Python 3.10 or later with TensorFlow or PyTorch, and Librosa for features. |
| Metrics | Per-class F1-score as mean and standard deviation over folds, and a confusion matrix. | Per-class F1-score as mean and standard deviation over folds, Distress recall, and the gap on the unseen environment. |
| Output at inference | Four class probabilities for each window, and the highest non-Normal probability as score s. | Class probabilities for Distress, Aggression and Normal, and the audio score a. |
| Current state | Volunteer data collection has started: six male volunteers and 324 planned recordings (144 Normal, 90 Struggle, 90 Forced Movement), recorded with phyphox. Falls come from the public datasets. _To be confirmed._ | All external corpora are consolidated: 22,368 clips (Distress 7,474, Aggression 6,633, Normal 8,261) in five folds with zero group leakage, plus an out-of-distribution set of 77 clips. The automated tests pass (71 of 71). The Stage 1 frozen-embedding baseline with a small head gave a 5-fold macro-F1 of 75.38% with a standard deviation of 1.38%, and a pooled Distress recall of 66.18%. End-to-end fine-tuning did worse on the one fold tested, so the frozen baseline is the current reference model. Original Urdu recordings: about 700 recordings from women are collected with a web app deployed on Railway, and more women and men are to be added. |

#### 4.8.2 Model Architecture

Fig. 4.16 shows the motion model. The input is a window of 100 time steps with 6 values each (three accelerometer and three gyroscope axes). The output is a vector of four probabilities. The motion threat score s is the highest probability among the three non-Normal classes. The design uses two stacked LSTM layers of 64 units each, then a dense layer of 32 units with a dropout of 0.3, and a softmax over four classes. The sizes are small enough for the inference limit of 30 ms per window on a mid-range phone.

*Figure text (extracted from the diagram, layout approximate):*

```text
Input Score s
100 × 6 2 LSTM layers Dense layer Softmax highest
64 units each 4 classes
(2 s at 50 Hz) non-Normal
Normal Activity, Fall/Collapse,
Struggle/Resistance, Forced Movement

```

**Fig. 4.16.** Architecture of the multiclass LSTM

Fig. 4.17 shows the audio model. The noise-cancelled signal at 16 kHz is cut into patches of 0.96 seconds, each with 96 frames of 64 Mel bands. The YAMNet body, which is pretrained on AudioSet [22, 23] and is built on a MobileNet-style network [12], turns every patch into an embedding of 1,024 values. The embeddings of a clip are pooled twice, once by their mean and once by their maximum, which gives 2,048 values for the clip. A small head then gives the

<!-- page 92 -->

three class probabilities. The head has a dense layer of 256 units with batch normalisation and a dropout of 0.3, a dense layer of 64 units with batch normalisation and a dropout of 0.2, and a softmax over three classes. The end-to-end model takes 48,000 raw samples, which is 3 seconds at 16 kHz. In the frozen baseline the YAMNet body is used as it is and only the head is trained. In the fine-tuning stages the body is also trained. The audio score _a_ is the threat probability, which is one minus the Normal probability. It lies between 0 and 1, like the motion score _s_ .

*Figure text (extracted from the diagram, layout approximate):*

```text
Audio YAMNet
Mel patches Embedding Head and
16 kHz, body
96 × 64 2,048 values softmax Score a
noise (pretrained on
(0.96 s) (mean, max) 3 classes
cancelled AudioSet)
Frozen baseline: body Stage 2: original
Stage 1: whole corpus
fixed, head trained Urdu clips only

```

**Fig. 4.17.** Architecture of the audio classifier and its training variants

Fig. 4.18 shows the fusion block. It is not a trained network. The two weights are tuned on data, the noise level of the surroundings moves them, and the final value is compared with a threshold. The threshold comes from ROC analysis and is moved by the sensitivity mode and, later, by the personal feedback.

*Figure text (extracted from the diagram, layout approximate):*

```text
Motion
score s
Compare
Weights Threat
with Trigger
W 1 + W 2 = 1 W 1 s  + W 2 a
threshold
Audio
score a
Threshold: ROC
analysis, mode,
Noise level personal feedback
(context)
Fig. 4.18. Fusion block

```

Table 4.12 summarises all models and says which parts are used unchanged.

<!-- page 93 -->

**Table 4.12.** Model summary

| **Model** | **Role** | **Input** | **Output** | **Trained by the** **team** | **Format** |
|---|---|---|---|---|---|
| Multiclass LSTM | Motion threat classes | Normalised window, 100 _×_6 | Four class probabilities | Yes, trained from scratch. | motion_ model.tflite |
| LSTM autoencoder [31] | Ablation baseline only | Same window | Anomaly rate | Yes. Not deployed. | None |
| YAMNet body | Audio features | Mel patches, 96_×_64 | Embedding of 2,048 values (mean and max pooling) | Used unchanged in the frozen baseline. Trained in Stage 1 and Stage 2. | Part of audio_ model.tflite |
| Audio head | Class decision | Embedding | Three class probabilities | Yes. | Part of audio_ model.tflite |
| MobileNet SSD | Person check | Camera frame | Person detection | No training is planned in the scope document. Used as a pretrained detector. | TensorFlow Lite |
| WebRTC VAD | Tier 1 filter | Audio chunk | Voice or no voice | Used unchanged. | Library |
| Fusion engine | Joins the scores | s, a and noise level | Threat score and trigger | Weights are tuned. There is no learned network. | Code |

### Chapter Summary

SheAlert is designed as a layered, event-driven system with all inference on the phone, and nine recorded decisions explain the main choices. The design models show the components, the data flows, the SOS sequence, the states of the alert and the audio cascade. The data design keeps the PIN, the home position and the audio buffer on the phone, and keeps no user key on the heatmap. Eight screens are described, six of them with mockups. The risk register lists twelve risks, and the sprint plan follows the Gantt chart. The two models and the fusion step have their pipeline and architecture drawn. Several sizes and the status of the motion model are still open and are marked To be confirmed.

<!-- page 94 -->

## Chapter 5: Implementation and Deployment

### Chapter Overview

This chapter describes how the design of Chapter 4 is turned into working software. It gives the core algorithms as pseudocode, the outside APIs and SDKs, the REST API of the backend, the implemented screens, the deployment set-up, and the way the models run on the phone. It does not reproduce source code. Where a part is designed but not yet built, it is marked as Proposed or Planned.

### 5.1 Algorithms

Eight algorithms carry the core behaviour of SheAlert. Each one below has its inputs, outputs, the idea behind it and its cost. The text names the module that owns it. Constants such as the 10-second stage length come from the requirements of Chapter 3. Values that are not fixed yet are written as symbols and marked To be confirmed.

Each algorithm has a status. Implemented means that it is built and tested in code. Partly implemented means that part of it is built, for example in Python, and that the rest, such as the integration in the Android app, is still to do. Proposed means that the design is written but the algorithm is not yet built or not yet confirmed as built. Table 5.1 gives the status of every algorithm, and a status line at the start of each subsection repeats it. The audio items are the most advanced.

**Table 5.1.** Implementation status of the algorithms

| **No.** | **Algorithm** | **Module** | **Status** |
|---|---|---|---|
| 5.1 | Sliding window and normalisation | M1 | Proposed. _To be confirmed._ |
| 5.2 | Noise cancellation | M3 | Partly implemented. Built and tested in Python. It takes about 7.6 ms per chunk. Android integration is pending. |
| 5.3 | Three-tier audio cascade | M3 | Partly implemented. Built and tested in Python, with Kotlin classes handed over for the app. The Tier 2 RMS limit was recalibrated from 8,000 to 1,500 after an audit (Table 3.3). Android integration is pending. |
| 5.4 | Two-stage YAMNet fine-tuning | M4 | Partly implemented. The data pipeline, the 5-fold runner and the frozen-embedding baseline exist. End-to-end fine-tuning did worse on the one fold tested. The Stage 2 script is tested in a dry run and waits for the field recordings. |
| 5.5 | Late fusion with adaptive weights | M5 | Partly implemented. Built and tested in Python, with a Kotlin class handed over. Android integration is pending. |
| 5.6 | ROC threshold selection | M5 | Partly implemented. The analysis script is built that computes the ROC curve, the precision-recall curve and Youden’s J. |
| 5.7 | Confirmation window with PIN | M6 | Partly implemented. A Kotlin class was handed over. Integration in the app is to be confirmed. |
| 5.8 | SOS delivery with SMS fallback | M7, M8 | Partly implemented. A Kotlin class for the alert payload was handed over. The rest is Proposed. |

#### 5.1.1 Sliding Window and Normalisation

**Status:** Proposed. The design is complete, and the motion pipeline is not yet confirmed as built.

This algorithm cuts the 50 Hz sensor stream into windows of 100 samples with a step of 50, and normalises each window with the mean and standard deviation found in training (FR-1.2, FR-1.3). Algorithm 5.1 gives the steps. Each window costs a fixed number of operations, so the work is constant per window, _O_ ( _W ·_ 6) with _W_ the window length. The memory is _O_ ( _W_ ).

#### 5.1.2 Noise Cancellation

**Status:** Partly implemented. The algorithm is built and tested in Python and takes about 7.6 ms per chunk. Its integration in the Android app is pending.

This step removes steady background noise before any other audio processing (FR-3.0). It subtracts an estimate of the noise power from each frame (spectral subtraction) and then applies a Wiener gain. Algorithm 5.2 gives the steps. For a chunk of _N_ samples and frames of

<!-- page 96 -->

#### Algorithm 5.1: SlidingWindowNormalise (Module M1)

**Input:** Stream of samples _xt ∈_ **R**<sup>6</sup> at 50 Hz; training mean _µ_ and standard deviation _σ_ (one value per axis); window length _W_ = 100; step _S_ = 50

**Output:** Normalised window _Z ∈_ **R**<sup>_W×_6</sup> for each completed window

- **1** _B ←_ empty buffer; _n ←_ 0;

- **2 foreach** _new sample xt_ **do**

- **3 if** _the sensor reports an error_ **then**

- **4** raise a flag to the fusion engine (FR-1.5);

- **5** append _xt_ to _B_ ; _n ← n_ + 1;

- **6 if** _|B| ≥ W_ **_and_** _n ≥ S_ **then**

- **7** _X ←_ the last _W_ samples of _B_ ;

- **8 for** _j ←_ 1 **to** 6 **do**

- **9** _Z· j ←_ ( _X· j − µ j_ ) _/σ j_ ;

- **10** send _Z_ to Module M2; drop the oldest _S_ samples from _B_ ; _n ←_ 0;

length _L_ , the cost is _O_ ( _N_ log _L_ ) because each frame needs one FFT and one inverse FFT. The method assumes that the noise changes slowly (CON-8). The noise power is estimated from the frames with the lowest energy, and the Wiener step smooths the gain. _To be confirmed._

#### Algorithm 5.2: NoiseCancel (Module M3)

**Input:** Audio chunk _c_ at 16 kHz; frame length _L_ ; hop _H_ ; window function _w_ ; noise power estimate _N_<sup>ˆ</sup> ( _k_ ); over-subtraction factor _α_ ; floor _β_

**Output:** Cleaned chunk _c_<sup>_′_</sup>

- **1 foreach** _frame fm of c with length L and hop H_ **do 2** _Xm ←_ FFT( _w · fm_ ); _Pm_ ( _k_ ) _←|Xm_ ( _k_ ) _|_<sup>2</sup> ; **3** _N_ ˆ _←_ UpdateNoise( _N_ ˆ _, Pm_ ); **4** _Sm_ ( _k_ ) _←_ max� _Pm_ ( _k_ ) _− αN_<sup>ˆ</sup> ( _k_ ) _, β Pm_ ( _k_ )�; // spectral subtraction **5** _Gm_ ( _k_ ) _← Sm_ ( _k_ ) _/_ � _Sm_ ( _k_ )+ _N_<sup>ˆ</sup> ( _k_ )�; // Wiener gain **6** _ym ←_ IFFT� _Gm · Xm_ �;

- **7** _c_<sup>_′_</sup> _←_ overlap-add of all _ym_ ;

**8 return** _c_<sup>_′_</sup> ;

#### 5.1.3 Three-Tier Audio Cascade

**Status:** Partly implemented. It is built and tested in Python, and Kotlin classes were handed over for the app. The Tier 2 RMS limit is 1,500. Its integration in the Android app is pending.

The cascade decides, for each audio chunk, whether the heavy model has to run (FR-3.2

<!-- page 97 -->

to FR-3.4, FR-3.6). Algorithm 5.3 gives the steps. A chunk leaves at the first tier it fails. Tier 1 and Tier 2 are cheap, and YAMNet runs only when two of the three Tier 2 conditions hold (BR-12). The noise cancellation costs _O_ ( _N_ log _L_ ) and the pitch estimate costs _O_ ( _N_ log _N_ ) with an FFT. YAMNet has a fixed cost for each patch of 0.96 seconds.

**Algorithm 5.3:** AudioCascade (Module M3 and M4)

**Input:** Audio chunk _c_ ; geofence state _g_ (outside or inside the home area); RMS limit _ρ_ = 1500; pitch limit _f_ 0<sup>_min_</sup> = 300 Hz; ZCR limit _ζ_ = 0 _._ 3 **Output:** Audio score _a_ , or _none_ **1 if** _g is inside the home geofence_ **then 2 return** _none_ ; **3** _x ←_ NoiseCancel( _c_ ); **4 if** _not_ VoiceActive( _x_ ) **then 5 return** _none_ ; // Tier 1 **6** _k ←_ [RMS( _x_ ) _> ρ_ ]+[Pitch( _x_ ) _> f_ 0<sup>_min_</sup> ]+[ZCR( _x_ ) _> ζ_ ]; // Tier 2 **7 if** _k <_ 2 **then 8 return** _none_ ; **9** _a ←_ YAMNetScore( _x_ ); // Tier 3 **10 return** _a_ ;

#### 5.1.4 Two-Stage YAMNet Fine-Tuning

**Status:** Partly implemented. The data pipeline, the 5-fold runner and the frozen baseline are built. End-to-end fine-tuning did worse on the one fold tested, and the Stage 2 script is tested only in a dry run.

This procedure trains and evaluates the audio model (FR-4.4). Algorithm 5.4 gives the steps. For each of the five speaker-stratified folds it trains three variants: a frozen baseline with a small head, Stage 1 on the whole corpus, and Stage 2 on the original Urdu recordings only. Augmentation is used on the original clips only (BR-16), and no speaker appears in both training and test data (BR-9). The cost is _O_ ( _K · E ·|D|· c_ ) for _K_ folds, _E_ epochs, _|D|_ training clips and _c_ the cost of one forward and backward pass. The baseline is cheaper, because it computes the embeddings once and then trains only the head.

<!-- page 98 -->

#### Algorithm 5.4: TwoStageFineTune (Module M4)

**Input:** Pretrained YAMNet _θ_ 0; full corpus _D_ ; original recordings _Do ⊂ D_ ; speaker-stratified folds _F_ 1 _,..., F_ 5; out-of-distribution set _Dood_

**Output:** Mean and standard deviation of per-class F1 for each variant, and the gap between _Fk_ and _Dood_

**1 for** _k ←_ 1 **to** 5 **do**

**2** _D_<sup>_tr_</sup> _k_<sup>_←D\Fk_;</sup><sup>_Dtr_</sup> _k_<sup>_,o_</sup> _← Do \ Fk_ ; **3** _hk ←_ TrainHead�Embed( _θ_ 0 _, D_<sup>_tr_</sup> _k_<sup>)</sup> �; // frozen baseline **4** _θk_<sup>(1)</sup> _←_ FineTune( _θ_ 0 _, D_<sup>_tr_</sup> _k_<sup>);</sup> // Stage 1 **5** _θk_<sup>(2)</sup> _←_ FineTune� _θk_<sup>(1)</sup><sup>_,_Augment(</sup><sup>_Dtr_</sup> _k_<sup>_,o_)</sup> �; // Stage 2 **6** evaluate _hk_ , _θk_<sup>(1)</sup> and _θk_<sup>(2)</sup> on _Fk_ and on _Dood_ (per-class F1);

**7** report the mean and standard deviation over _k_ , and the generalisation gap;

#### 5.1.5 Late Fusion with Adaptive Weights

**Status:** Partly implemented. It is built and tested in Python, and a Kotlin class was handed over. Its integration in the Android app is pending.

The fusion step turns the two scores into one threat score and compares it with the threshold (FR-5.1, FR-5.2). Algorithm 5.5 gives the steps. The weights depend on the noise level of the surroundings and always add up to 1 (BR-8). If one stream is missing because of a flag, the other stream is used alone, which keeps the system working in the sensor-only mode (FR-2.5). The cost is constant for each pair of scores. When Tier 1 or Tier 2 stops the cascade before YAMNet, the audio score is _a_ = 0. The stream counts as present, not missing.

#### Algorithm 5.5: FuseScores (Module M5)

**Input:** Motion score _s_ (or _none_ ); audio score _a_ (or _none_ ); noise level _ℓ_ ; weight table _W_ tuned on data; sensitivity mode _m_ ; personal setting _u_

**Output:** Trigger (true or false) **1** _q ←_ Context( _ℓ_ ); ( _W_ 1 _,W_ 2) _← W_ [ _q_ ]; // _W_ 1 + _W_ 2 = 1 ; _W_ 1 larger when noisy **2 if** _a is none_ **_or_** _the audio flag is set_ **then 3** _t ← s_ ;

**4 else if** _s is none_ **_or_** _the sensor flag is set_ **then 5** _t ← a_ ; **6 else 7** _t ← W_ 1 _· s_ + _W_ 2 _· a_ ; **8** _T ←_ Threshold( _m, u_ ); // ROC threshold moved by mode and personal setting **9 return** _t ≥ T_ ;

<!-- page 99 -->

#### 5.1.6 ROC Threshold Selection

**Status:** Partly implemented. The analysis script is built. The default threshold is fixed when the analysis is run on the final held-out set.

The default threshold is chosen once, on a held-out set that was not used for training or for tuning the weights (FR-5.3). Algorithm 5.6 gives the steps. It sorts the scores and sweeps the threshold from high to low, which gives the ROC curve [14]. The cost is _O_ ( _n_ log _n_ ) for _n_ held-out examples. The analysis script computes Youden’s J, and the three modes use the thresholds 0.65, 0.50 and 0.35. The default threshold is the point with the largest Youden’s J on the held-out set. The value 0.50 is used until that analysis is run.

**Algorithm 5.6:** SelectThreshold (Module M5)

**Input:** Held-out threat scores _ti_ and labels _yi ∈{_ 0 _,_ 1 _}_ for _i_ = 1 _,..., n_ ; selection rule _R_ **Output:** Threshold _T_<sup>_∗_</sup> and the ROC curve

**1** sort the pairs ( _ti, yi_ ) by _ti_ in descending order;

**2** _P ←_ # _{yi_ = 1 _}_ ; _N ←_ # _{yi_ = 0 _}_ ; _TP ←_ 0; _FP ←_ 0; curve _←_ [];

**3 for** _i ←_ 1 **to** _n_ **do**

- **4 if** _yi_ = 1 **then** _TP ← TP_ + 1;

- **5 else** _FP ← FP_ + 1; **6 if** _i_ = _n_ **_or_** _ti̸_ = _ti_ +1 **then**

- **7** append ( _FP/N, TP/P, ti_ ) to the curve;

**8** _T_<sup>_∗_</sup> _←_ the threshold of the curve point chosen by _R_ ;

**9 return** _T_<sup>_∗_</sup> _, curve_ ;

#### 5.1.7 Confirmation Window with PIN

**Status:** Partly implemented. A Kotlin class was handed over. Its integration in the app is to be confirmed.

The confirmation window gives the user two chances to cancel (FR-6.1 to FR-6.3, BR-5, BR-6). Algorithm 5.7 gives the steps. A wrong PIN is cleared and does not stop the countdown. The work per time tick is constant, and the total time is fixed at 20 seconds.

<!-- page 100 -->

#### Algorithm 5.7: ConfirmSafety (Module M6)

**Input:** Trigger from the fusion engine; stored PIN hash _h_ ; stage length _Ts_ = 10 s **Output:** CANCELLED or CONFIRMED

**1 for** _stage ←_ 1 **to** 2 **do**

- **2** start a countdown of _Ts_ seconds;

- **3 if** _stage_ = 1 **then** set minimum brightness and soft vibration;

- **4 else** play a loud beep and flash the screen;

- **5 while** _time is left_ **do**

- **6 if** _the user has entered 4 digits on the keypad_ **then**

- **7 if** Hash( _PIN_ ) = _h_ **then** stop all alerts; **return** _CANCELLED_ ;

- **8 else** clear the entry and keep counting down;

- **9 return** *CONFIRMED*;

#### 5.1.8 SOS Delivery with SMS Fallback

**Status:** Partly implemented. A Kotlin class for the alert payload was handed over. The delivery and the SMS fallback are Proposed.

After a confirmed alert, the camera check runs, the alert is packed and it is sent (FR-7.1, FR-7.3, FR-8.1 to FR-8.3, FR-8.5). Algorithm 5.8 gives the steps. The camera can fail or time out and the alert still goes out (BR-3). Contacts that have not acknowledged the push after 60 seconds get an SMS (BR-7). The cost is _O_ ( _|C|_ ) sends for _|C|_ contacts.

#### Algorithm 5.8: DeliverSOS (Modules M7 and M8)

**Input:** Contacts _C_ ; position _p_ ; rolling audio buffer _B_ ; acknowledgement window _Ta_ = 60 s **Output:** Delivery status for each contact

**1 if** _|C|_ = 0 **then**

**2 return** _BLOCKED_ ; // BR-1

- **3** _r ←_ CameraCheck(2 to 3 s); **if** _the camera failed or timed out_ **then** _r ← none_ ;

- **4** _payload ←_ Pack( _p,_ last 5 s of _B,_ snapshot of _r_ if any);

- **5 foreach** _c ∈ C_ **do**

**6** SendPush( _c, payload_ );

- **7** _t_ 0 _←_ now;

- **8 while** _now −t_ 0 _< Ta_ **_and_** _some contact has not acknowledged_ **do**

- **9** wait for acknowledgements;

- **10 foreach** _c ∈ C without acknowledgement_ **do**

- **11** SendSMS( _c,_ text with position of _p_ );

- **12** record the result in the alert log; **return** _status of each contact_ ;

<!-- page 101 -->

### 5.2 External APIs and SDKs

Table 5.2 lists the outside APIs, SDKs and tools that the project uses, with the version named in the scope document. _To be confirmed._

**Table 5.2.** External APIs, SDKs and tools

| **Name and version** | **Description** | **Purpose of usage** | **Function or class used** |
|---|---|---|---|
| Android Sensor API, Android 10 (API 29) and above | Access to the phone sensors. | Read accelerometer and gyroscope at 50 Hz (FR-1.1). | SensorManager and SensorEventListener. |
| Android foreground services [27], Android 14 rules | Services that may run in the background with a notification. | Keep the microphone pipeline running (FR-3.1). | Service with foregroundServiceType microphone. |
| Android AudioRecord, API 29 and above | Raw audio capture. | Capture 16 kHz, 16-bit mono audio. | AudioRecord class. |
| PowerManager wake lock, API 1 and above | Keeps the CPU awake with the screen off. | Keep sensing alive when the phone is locked. | PARTIAL_WAKE_LOCK. |
| FusedLocation-ProviderClient, latest | Location from GPS, Wi-Fi and mobile network. | Geofence check and SOS position (FR-3.6, FR-8.1). | FusedLocationProviderClient with low-power priority. |
| Android SmsManager, API 1 and above | Sends SMS from the app. | SMS fallback (FR-8.3). | SmsManager text-message send. |
| Battery Optimisations API, API 23 and above | Controls for the vendor battery optimiser. | Ask the user to whitelist the app (FR-9.1). | The ignore-battery-optimisations request. |
| Firebase Cloud Messaging, latest | Push notification service. | Send the SOS and receive the acknowledgement (FR-8.2). | FirebaseMessaging client and the FCM send API. |
| TensorFlow Lite, 2.x | Runtime for small models on phones. | Run the motion, audio and camera models. | Interpreter class. |
| YAMNet, TensorFlow Hub [22] | Pretrained audio event classifier. | Base of the audio model (FR-3.4, FR-4.4). | The yamnet/1 model and its embeddings. |
| MobileNet SSD, latest [12] | Small object detector. | Person check (FR-7.1). | The person class of the detector. |
| WebRTC VAD, latest | Voice activity detector. | Tier 1 filter (FR-3.2). | The VAD module of WebRTC. |
| SciPy and WebRTC noise suppression, latest | Signal processing tools. | Prototype and compare noise cancellation (FR-3.0). | FFT and filtering routines. |
| Flutter 3.x with Dart | Cross-platform UI toolkit. | The whole user interface (M9). | Platform channels to the Kotlin service. |
| FastAPI 0.100 and above (Python) | Web framework. | Backend for alert forwarding and contact relay (FR-8.4). | Routers and a JWT check on protected routes. |
| Librosa 0.10 and above | Audio analysis library. | MFCC and Mel features in training (FR-4.3). | Mel-spectrogram and MFCC functions. |
| scikit-learn 1.x | Machine learning tools. | ROC, F1, precision, recall and Cohen’s Kappa. | ROC-curve, F1 and Kappa functions. |
| TensorFlow or PyTorch 2.x, Python 3.10 and above | Deep learning frameworks. | Train the LSTM and fine-tune YAMNet. | Model, layer and training APIs. |
| Android Battery Historian, latest | Battery analysis tool. | Benchmark battery use (OB-5). | Report from a bug report file. |
| phyphox, latest | Sensor recording app with CSV export and a timed run. | Record volunteer motion data (FR-2.8). | Timed Run and CSV export of accelerometer and gyroscope. |

### 5.3 REST API Specification

**Status:** Proposed. The REST API below is the designed interface of the backend. It is not yet confirmed as built, and the routes are the contract that the backend and the app are to follow.

The backend serves the REST API below under the base path /api/v1. Every route except register and health needs a JWT in the Authorization header. The administrative routes also need the admin role (FR-8.4, NFR-17). Requests and responses use JSON. Errors use the standard HTTP codes. A call that fails on the backend never stops the local alert flow or the SMS fallback (CI-3). The implementation status of the backend is still to be confirmed. _To be confirmed._

<!-- page 103 -->

**Table 5.3.** REST API of the backend (proposed)

| **API ID** | **Method** | **Endpoint** | **Purpose** | **Authentication** | **Request** | **Success response** | **Errors** |
|---|---|---|---|---|---|---|---|
| API-1 | POST | /auth/register | Create a user record for a new install. | None | Body: display_name, fcm_token. | 201: user_id, access_token, refresh_token. | 422 invalid body. |
| API-2 | POST | /auth/token | Get a new access token. | Refresh token in the body | Body: user_id, refresh_token. | 200: access_token, expires_in. | 401 invalid or expired token. |
| API-3 | GET | /contacts | List the contacts of the user. | User JWT | None. | 200: list of contact_id, name, relationship, phone_number. | 401 no or bad token. |
| API-4 | POST | /contacts | Add a contact (UC-1). | User JWT | Body: name, phone_number, optional relationship. | 201: contact_id. | 401; 422 invalid number; 409 contact exists. |
| API-5 | DELETE | /contacts/{contact_id} | Remove a contact. | User JWT | Path: contact_id. | 204 no content. | 401; 404 not found; 409 last contact of an active user (BR-1). |
| API-6 | POST | /alerts | Forward an SOS alert and start delivery (UC-5). | User JWT | Body: created_at, latitude, longitude, threat_score, audio clip, optional snapshot. | 201: alert_id and the delivery status of each contact. | 401; 413 payload too large; 422 invalid body; 503 push service down. |
| API-7 | GET | /alerts/{alert_id} | Read the status of an alert. | User JWT of the owner | Path: alert_id. | 200: status and deliveries (channel, sent_at, acknowledged_at). | 401; 403 not the owner; 404 not found. |
| API-8 | POST | /alerts/{alert_id}/ack | Record the one-tap acknowledgement of a contact. | Alert-scoped token from the push | Path: alert_id. Body: contact_id. | 200: acknowledged_at. Repeat calls return the same time. | 401 bad token; 404 not found. |
| API-9 | POST | /alerts/{alert_id}/ feedback | Store the true or false label (UC-6). | User JWT of the owner | Body: label. | 201: feedback_id. | 401; 403; 404; 409 label already exists; 422 invalid label. |
| API-10 | GET | /heatmap | Return anonymous heatmap points (UC-7). | User JWT | Query: bounding box, days (default 30). | 200: list of latitude, longitude, recorded_at. No user key. | 400 bad box; 401. |
| API-11 | GET | /admin/alerts | List alerts for administration (FR-8.4). | Admin JWT | Query: page, page_size. | 200: page of alerts. | 401; 403 not an admin. |
| API-12 | GET | /health | Report that the service is running. | None | None. | 200: status. | 503 service unavailable. |

<!-- page 105 -->

### 5.4 Implemented User Interface

The screens that the team builds are the screens of Table 4.7. Table 5.4 says which ones are implemented. The status of the Flutter app is not yet confirmed, so every screen is listed as Planned. _To be confirmed._ When a screen is built, its screenshot goes into the images folder under the file name shown in the table and appears in the figure below.

**Table 5.4.** Implementation status of the screens

| **Screen** | **Status** | **Screenshot file** | **Related requirement or use case** |
|---|---|---|---|
| S-1 Onboarding | Planned | images/app_s1.png | FR-9.1, FR-9.7, FR-6.3, UC-1, UC-2 |
| S-2 Dashboard | Planned | images/app_s2.png | FR-9.2, FR-3.6, UC-3 |
| S-3 Stage 1 prompt | Planned | images/app_s3.png | FR-6.1, FR-6.3, UC-4 |
| S-4 Stage 2 prompt | Planned | images/app_s4.png | FR-6.2, FR-6.3, UC-4 |
| S-5 SOS sent | Planned | images/app_s5.png | FR-8.1 to FR-8.3, FR-9.5, UC-5, UC-6 |
| S-6 Settings | Planned | images/app_s6.png | FR-9.3, FR-9.7, FR-6.3, UC-1, UC-2, UC-8 |
| S-7 Incident heatmap | Planned | images/app_s7.png | FR-9.6, UC-7 |
| S-8 Permission warning | Planned | images/app_s8.png | FR-9.4 |

### 5.5 Deployment

Table 5.5 describes the environments. The deployment diagram is Fig. 4.2. The app is delivered as an Android APK, and the backend and Firebase serve it from outside the phone.

**Table 5.5.** Environments and operational set-up

| **Item** | **Purpose** | **Specification** |
|---|---|---|
| Development | Write and train. | Team computers with VS Code and Android Studio, Python 3.10 or later for models and the backend, Flutter and Kotlin for the app. |
| Testing | Test on real phones. | Physical Android phones of three tiers (budget, mid-range, flagship) running Android 10, 12 and 14, with a test Firebase project. _To be confirmed._ |
| Data collection (audio) | Collect original Urdu recordings. | The SheAlert Audio Dataset Collector, a web app deployed on Railway. About 700 recordings from women are collected so far, and more women and men are to be added. |
| Data collection (motion) | Record volunteer motion data. | One Android phone with the phyphox app set to 50 Hz where the phone allows it, using a timed run. The real sampling rate is checked on a test recording before the full collection. Files are exported as CSV, named by subject, class, scenario and trial, and listed in metadata.csv. |
| Staging | Try a release before the demo. | _To be confirmed._ |
| Production (demo) | Live demonstration and user scenario tests. | The release APK installed on the demo phones, the FastAPI backend and the Firebase project. _To be_ _confirmed._ |
| Server set-up | Run the backend. | FastAPI runs under an ASGI server. The administrative routes are protected by JWT._To be confirmed._ |
| Secrets and configuration | Keep credentials safe. | The JWT signing key and the Firebase service account are read from environment variables on the server. They are never stored in the code or in the repository and never printed in logs or in this document. |
| CI/CD | Build and release. | _To be confirmed._ |
| Backup and monitoring | Protect data and see problems. | Health route API-12 for monitoring, and delivery status in the alert records. _To be confirmed._ |
| Rollback | Return to a working version. | The previous APK and the previous backend version are kept, so that a failed release can be replaced by the last working one. |

### 5.6 Inference and Deployment Architecture

Inference runs entirely on the phone. Fig. 5.1 shows how data moves from the sensors to the alert, and Table 5.6 gives the specification of each part.

**Table 5.6.** Inference and deployment architecture

| **Aspect** | **Specification** |
|---|---|
| Client | A Kotlin foreground service for sensing and inference, and the Flutter app for the screens, joined by platform channels. |
| APIs | Android sensor, audio, location and SMS APIs on the phone. FCM and the REST API of Section 5.3 only for the alert. |
| Preprocessing | Motion: windows of 100 samples by 6 axes, z-score. Audio: noise cancellation, then Tier 1 voice check and Tier 2 rules on the cleaned signal. |
| Model serving | TensorFlow Lite interpreters for the motion model, the audio model and the camera model, loaded from the app package. Updating a model needs a new app release. |
| Postprocessing | Motion score s from the highest non-Normal class, audio score a from the audio head, weighted fusion and comparison with the threshold of the mode and the user. |
| Storage | The 5-second audio buffer stays in memory. Settings, personal threshold, alert log and feedback are stored on the phone. Nothing else is stored during normal monitoring (CON-11, NFR-20). |
| Security | No audio or video leaves the phone except the clip inside an SOS (NFR-19). The PIN is stored as a salted hash. Backend calls use JWT. |
| Latency and throughput | Motion windows at 50 Hz with a pipeline latency below 20 ms and model inference below 30 ms per window on a mid-range phone. Camera inference below 500 ms. Audio runs in chunks, and YAMNet runs only after Tier 2 passes. End-to-end detection latency has no fixed target and is reported as the median and the 95th percentile (NFR-4). |
| Failure handling | A lost sensor or microphone raises a flag and the other stream carries on. A failed camera never stops the SOS. A missing push acknowledgement leads to SMS after 60 seconds. A model that cannot load marks its module unavailable. |
| Monitoring | On-device event log without raw audio or the PIN, counters of Tier 1, Tier 2 and YAMNet calls, and Android Battery Historian for battery tests. |

### Chapter Summary

Eight algorithms define the core of SheAlert, from the sliding window to the SOS delivery, and each has its inputs, outputs and cost. The audio side is the most advanced, with a working Android cascade and a frozen baseline model, and the other items are listed as Proposed. Nineteen outside APIs and tools, and a REST API with twelve routes, are specified. The screens are not yet confirmed as built, so they are listed as Planned, and the deployment set-up has several open items that are marked To be confirmed. All inference runs on the phone, with failure handling for each part.

<!-- page 108 -->

*Figure text (extracted from the diagram, layout approximate):*

```text
Client Motion
Kotlin preprocessing
foreground window,
service z-score
Model serving Postprocessing
Alert logic
TFLite fusion,
M6, M7, M8
interpreters threshold
Audio
preprocessing
noise cancel,
VAD, rules
Storage: in-memory buffers,
Backend and Firebase
local settings, alert log

```

*Figure text (extracted from the diagram, layout approximate):*

```text
Fig. 5.1. Inference and deployment architecture on the phone

```

<!-- page 109 -->

## Chapter 6: Testing, Evaluation and Conclusion

### Chapter Overview

This chapter gives the test plan of SheAlert and the evidence that exists so far. It has the unit, functional, business rule, integration and non-functional tests, a summary with a defect log, the requirements traceability matrix, the data provenance and evaluation protocol of the two models, and the conclusion with limitations and future work. Test IDs use the prefixes UT, FT, BT, IT and NF. BT is used for business rule tests so that it is not confused with the business rules BR-1 to BR-17. A test that has not been run is marked Planned, and its actual result reads “To be filled after execution”. No result in this chapter is invented.

### 6.1 Unit Testing

Unit tests check one function or component at a time with valid, invalid and boundary inputs. Table 6.1 lists them. Only UT-06 has been run so far.

**Table 6.1.** Unit test cases

| **No.** | **Test case** | **Input attribute and** **value** | **Expected result** | **Actual result** | **Result** |
|---|---|---|---|---|---|
| UT-01 | Cut a stream into windows | 300 consecutive 6-axis samples numbered 1 to 300 | 5 windows of 100 samples, ending at samples 100, 150, 200, 250 and 300. Neighbouring windows share 50 samples. | To be filled after execution | Planned |
| UT-02 | Normalise a window | A window equal to the training mean; a window equal to the mean plus one standard deviation | All outputs are 0 in the first case and all outputs are 1 in the second. | To be filled after execution | Planned |
| UT-03 | Raise the sensor flag | Sensor listener removed during a run | A flag goes to the fusion engine. | To be filled after execution | Planned |
| UT-04 | Check the motion output | Any normalised window | The four probabilities add up to 1 and the score s lies between 0 and 1. | To be filled after execution | Planned |
| UT-05 | Check the motion split | Subject lists of the training and test sets of every fold | No subject is in both sets. | To be filled after execution | Planned |
| UT-06 | Check the audio folds | Fold of every clip outside the out-of-distribution set, with the group of each clip | No group appears in two folds. | Zero group leakage in all five folds, as reported by the consolidated pipeline. | Pass |
| UT-07 | Run noise cancellation | One second of silence; a clip with steady noise | The output has the same length and no invalid values, and the noise power of the second clip is lower. | To be filled after execution | Planned |
| UT-08 | Run Tier 1 | A chunk of silence; a chunk with speech | Silence is discarded and speech is passed on. | Covered by automated tests of the audio pipeline (test_ cascade.py with 12 tests, test_ fusion.py with 7 tests). The match to this exact case is still to be confirmed. | In progress |
| UT-09 | Apply the Tier 2 rule at its limits | RMS 1,500, pitch 300 Hz and ZCR 0.3 exactly; then values just above two of the three limits | At the limits no condition holds and the chunk is rejected. With two conditions above their limits the chunk is passed. | Covered by automated tests of the audio pipeline (test_ cascade.py with 12 tests, test_ fusion.py with 7 tests). The match to this exact case is still to be confirmed. | In progress |
| UT-10 | Detect a lost microphone | An audio gap of 4.9 s; an audio gap of 5.0 s | No flag at 4.9 s. A flag at 5.0 s. | Covered by automated tests of the audio pipeline (test_ cascade.py with 12 tests, test_ fusion.py with 7 tests). The match to this exact case is still to be confirmed. | In progress |
| UT-11 | Check the fusion formula | s = 0.6 and a = 0.2 with W1 = 0.7 and W2 = 0.3; then W1 = 1 | Threat score 0.48 in the first case, and the threat score equals s in the second. | Covered by automated tests of the audio pipeline (test_ cascade.py with 12 tests, test_ fusion.py with 7 tests). The match to this exact case is still to be confirmed. | In progress |
| UT-12 | Check the fusion fallback | Audio flag set; sensor flag set | The threat score equals s when the audio flag is set, and equals a when the sensor flag is set. | Covered by automated tests of the audio pipeline (test_ cascade.py with 12 tests, test_ fusion.py with 7 tests). The match to this exact case is still to be confirmed. | In progress |
| UT-13 | Check the ROC computation | Scores 0.9, 0.8, 0.7, 0.6, 0.55, 0.4 with labels 1, 1, 0, 1, 0, 0 | ROC points as in Table D.3 and an area of 8/9, about 0.889. | Covered by test_roc_ analysis.py. The match to this exact case is still to be confirmed. | In progress |
| UT-14 | Check the PIN | Correct 4-digit PIN; wrong PIN; 3 digits; 5 digits | The correct PIN is accepted. The wrong PIN and the 3-digit and 5-digit inputs are rejected. | To be filled after execution | Planned |
| UT-15 | Check the geofence radius | 49 m, 50 m, 100 m, 500 m and 501 m | 49 m and 501 m are rejected. The other values are accepted. The default is 100 m. | To be filled after execution | Planned |
| UT-16 | Check contact entry | Empty number; invalid number; valid number | The first two are rejected with a message. The valid entry is saved. | To be filled after execution | Planned |
| UT-17 | Check the SMS timer | No acknowledgement at 59 s and at 60 s on a simulated clock; an acknowledgement at 30 s | No SMS at 59 s, an SMS at 60 s, and no SMS when the acknowledgement came at 30 s. | To be filled after execution | Planned |
| UT-18 | Check the contact guard | Zero contacts; one contact | The SOS is blocked with zero contacts and allowed with one. | To be filled after execution | Planned |
| UT-19 | Check the heatmap record | One stored heatmap point | Only latitude, longitude and timestamp are present. | To be filled after execution | Planned |
| UT-20 | Check the JWT guard | Admin route with no token, an invalid token, a user token and an admin token | The results are 401, 401, 403 and 200. | To be filled after execution | Planned |
| UT-21 | Check model parity | A batch of held-out clips through the TensorFlow Lite model and through the Keras model | The class predictions agree, and the largest probability difference is reported. | 50 held-out clips: 100% class agreement. An earlier FP16 audit on 100 clips gave a largest difference of 0.3581 and 99% agreement. | In progress |
| UT-22 | Check the context weights | A noisy context and a quiet context | W1 is larger in the noisy context, and W1 plus W2 equals 1 in both. | To be filled after execution | Planned |

<!-- page 113 -->

### 6.2 Functional Testing

Functional tests check each module against its requirements and use cases. FT-20 to FT-27 cover the research tasks that are also requirements. Table 6.2 lists them.

**Table 6.2.** Functional test cases

| **No.** | **Test case** | **Input attribute** **and value** | **Expected result** | **Actual result** | **Result** |
|---|---|---|---|---|---|
| FT-01 | Finish onboarding without a contact | The contact step is skipped | The app blocks the step and asks for at least one contact. | To be filled after execution | Planned |
| FT-02 | Add a contact | Name and a valid phone number | The contact is stored and shown in the list as Added. | To be filled after execution | Planned |
| FT-03 | Save a home geofence | A live fix with the default radius | The home position is stored, the radius is 100 m, and the dashboard status updates. | To be filled after execution | Planned |
| FT-04 | Cross the geofence | Walk out of the home area and back in | The dashboard shows Monitoring On outside and Paused, At Home inside, within the lag of NFR-8. | To be filled after execution | Planned |
| FT-05 | Watch the dashboard while monitoring | App in the background with the screen off | The gauge follows the live score, the module statuses show, and the scores are logged. | To be filled after execution | Planned |
| FT-06 | Run a Stage 1 alert | An injected score above the threshold | A 10-second countdown with minimum brightness, soft vibration, no sound and a large PIN keypad. | To be filled after execution | Planned |
| FT-07 | Check that Stage 2 follows Stage 1 | The correct PIN in Stage 1; in a second run, do nothing | After a correct PIN there is no Stage 2. Without a cancel, Stage 2 starts with beep and flash. | To be filled after execution | Planned |
| FT-08 | Cancel with the correct PIN | The correct PIN in Stage 1; the correct PIN in Stage 2 | The alert is cancelled and monitoring resumes. | To be filled after execution | Planned |
| FT-09 | Try a wrong PIN | A wrong PIN, then wait | The countdown continues and the alert is not cancelled. | To be filled after execution | Planned |
| FT-10 | Send an SOS | Let both stages run out | The contacts receive the push with position and a 5-second clip, and the SOS sent screen appears. | To be filled after execution | Planned |
| FT-11 | Send an SOS with a failing camera | Camera permission denied; camera in use; camera disabled | The SOS is still sent, without a snapshot. | To be filled after execution | Planned |
| FT-12 | Use the SMS fallback | Block the push delivery | An SMS is sent 60 seconds after the push. | To be filled after execution | Planned |
| FT-13 | Acknowledge an alert | A contact taps the acknowledgement | The row Contact acknowledged on the SOS sent screen changes from Waiting for that contact. | To be filled after execution | Planned |
| FT-14 | Give feedback | Tap False alarm and Send feedback on the SOS sent screen | The label is stored with the alert. | To be filled after execution | Planned |
| FT-15 | Change the sensitivity mode | Select Safe, Standard and Aggressive | The threshold is higher, default and lower, and the dashboard shows the mode. | To be filled after execution | Planned |
| FT-16 | View the heatmap | Open the Map tab | The zones are drawn with the note about GPS and timestamps, and no personal data appears. | To be filled after execution | Planned |
| FT-17 | Revoke a permission | Revoke the microphone permission | A red notification appears at the next foreground event and stays until the permission is granted. | To be filled after execution | Planned |
| FT-18 | Start audio outside the geofence | Leave the home area | The audio pipeline starts and the Android microphone indicator comes on. Inside the area it is off. | To be filled after execution | Planned |
| FT-19 | Use the sensor-only fallback | Disable the microphone | Motion scores still reach the fusion engine. | To be filled after execution | Planned |
| FT-20 | Run the placement study | Phone in pocket, in bag and in hand | Multiclass accuracy for each placement is reported. | To be filled after execution | Planned |
| FT-21 | Compare the autoencoder baseline | The same test set for the multiclass LSTM and the autoencoder | Per-class F1 is compared with the anomaly-detection rate, and the difference is reported. | To be filled after execution | Planned |
| FT-22 | Collect volunteer motion data | 15 to 20 volunteers, three scenarios, three repetitions each | Each volunteer has a signed consent form, and every repetition of 10 to 15 seconds is stored with an anonymous ID. | Collection has started with six male volunteers (S01 to S06). The collection guide records agreement to take part. _To be_ _confirmed._ | In progress |
| FT-23 | Record original Urdu audio | 20 to 30 volunteers in six environments | 25 clips per volunteer, the quality rules applied, and Cohen’s Kappa reported against the target of 0.80. | About 700 recordings from women have been collected with the SheAlert Audio Dataset Collector web app, deployed on Railway. Collection of more women and of men continues. | In progress |
| FT-24 | Integrate the public corpora | All eight external sources | The class mapping is applied, the clip count per source and class is recorded, and the licence of each source is kept. | All external corpora are downloaded and the consolidated pipeline holds 22,368 clips outside the OOD set in five folds plus 77 OOD clips. Its automated tests pass. The count per source is still to be listed. | In progress |
| FT-25 | Run the ablation study | Conditions (a) to (f) on one identical held-out set | A table of per-class F1, false-alarm rate and latency, and the relative reduction between (c) and (d). | To be filled after execution | Planned |
| FT-26 | Check the dataset release | The release folder | Only original recordings, a data card and the licence are present, and no SEMOUR clips. | To be filled after execution | Planned |
| FT-27 | Compare two and three modalities | Test set with camera results | The precision of the two-modality and the three-modality systems is reported. | To be filled after execution | Planned |

### 6.3 Business Rules Testing

Each rule is tested with a decision table that lists the combinations of conditions and the action that must follow. Table 6.3 lists them.

**Table 6.3.** Business rule test cases

| **BR test** **ID** | **Related** **BR** | **Conditions** | **Expected action** | **Actual** **action** | **Result** |
|---|---|---|---|---|---|
| BT-01 | BR-1 | Contacts: none, or one or more. Action: turn monitoring on | Blocked with a message when there is no contact. Allowed otherwise. | To be filled after execution | Planned |
| BT-02 | BR-2 | Phone inside the geofence, or outside | Audio off inside. Audio on outside. | To be filled after execution | Planned |
| BT-03 | BR-3 | Camera works, fails, or is not available | The SOS is sent in all three cases. | To be filled after execution | Planned |
| BT-04 | BR-5, BR-6 | Stage 1 and Stage 2: cancel with PIN, wrong PIN, or no action | A cancel with the PIN stops the alert in that stage. A wrong PIN or no action moves on. After Stage 2 without a cancel the SOS starts. | To be filled after execution | Planned |
| BT-05 | BR-7 | Acknowledgement within 60 seconds, or none | No SMS when acknowledged. An SMS to every contact without an acknowledgement otherwise. | To be filled after execution | Planned |
| BT-06 | BR-8, BR-11 | Weights add up to 1, or not. Radius 50 to 500 m, or outside | Accepted when valid. Rejected otherwise. | To be filled after execution | Planned |
| BT-07 | BR-9 | A subject appears in both training and test data, or does not | The split is rejected when a subject appears in both. Accepted otherwise. | To be filled after execution | Planned |
| BT-08 | BR-12 | RMS, pitch and ZCR conditions: TTT, TTF, TFT, FTT, TFF, FTF, FFT, FFF (T means above the limit) | Pass for the first four combinations. Reject for the last four. | To be filled after execution | Planned |
| BT-09 | BR-14 | The location fix fails for a long time | Monitoring continues as if the user were outside the geofence. | To be filled after execution | Planned |
| BT-10 | BR-4, BR-10 | A heatmap point is stored; a volunteer asks to withdraw | The point has no user key. All clips of the volunteer are deleted. | To be filled after execution | Planned |
| BT-11 | BR-13, BR-16 | Clip length 2.9 s and 3.0 s; a clipped clip; SNR 9 dB and 10 dB; one class at 41% | 2.9 s, the clipped clip and 9 dB are rejected. 3.0 s and 10 dB are accepted. The class at 41% is flagged. Augmentation is applied to original clips only. | To be filled after execution | Planned |
| BT-12 | BR-15 | Feedback for 13 days, or for 14 days | The threshold is unchanged at 13 days and adjusted at 14 days. | To be filled after execution | Planned |

### 6.4 Integration Testing

Integration tests check that the modules work together, that data and flags move across the interfaces, and that a failure in one part does not break the others. Table 6.4 lists them.

**Table 6.4.** Integration test cases

| **No.** | **Integrated** **compo-** **nents** | **Test scenario** | **Expected result** | **Actual result** | **Result** |
|---|---|---|---|---|---|
| IT-01 | M1, M2, M5 | Feed a recorded motion session through the whole motion path | 50 samples per second for each sensor, scores reach the fusion engine, and each window takes under 20 ms. | To be filled after execution | Planned |
| IT-02 | M3, M4, M5 | Play test audio (silence, noise, speech, a scream) through the audio path | Silence is discarded, YAMNet runs only after Tier 2 passes, and the audio score reaches the fusion engine. | The Python pipeline simulator passes five scenarios: ambient silence, conversational speech, a scream with a struggle, a disconnected microphone and running motion. Android integration is pending. | In progress |
| IT-03 | M5, M6 | Raise the fused score above the threshold | Stage 1 starts at once. | To be filled after execution | Planned |
| IT-04 | M6, M7, M8 | Let both stages run out with the camera on, then with it off | The camera check runs for 2 to 3 seconds, the payload is packed, and the SOS goes out when the camera fails. | To be filled after execution | Planned |
| IT-05 | M8, Firebase, a contact phone | Send an SOS to a test contact | The push arrives, and the tap on the acknowledgement returns to the user’s phone. | To be filled after execution | Planned |
| IT-06 | M8, Sms-Manager | Block Firebase and wait 60 seconds | The SMS is sent, and a send failure is recorded. | To be filled after execution | Planned |
| IT-07 | M8, FastAPI backend | Forward an alert with a valid and an invalid token | 201 with the delivery status for the valid token, and 401 for the invalid token. | To be filled after execution | Planned |
| IT-08 | M9, backend | Add a contact, read the heatmap and send feedback | The calls succeed, the data matches the database, and the heatmap has no user key. | To be filled after execution | Planned |
| IT-09 | M9, M5 | Change the mode, then give feedback | The threshold follows the mode, and the personal threshold changes after two weeks of feedback. | To be filled after execution | Planned |
| IT-10 | Foreground service, phone vendors | Run monitoring with the screen off on MIUI, One UI, ColorOS and EMUI phones, with and without whitelisting | Monitoring continues after whitelisting, and the behaviour without it is documented. | To be filled after execution | Planned |
| IT-11 | M1, M3, M5 | Disable the motion sensors, then the microphone, one at a time | A flag is raised, the other stream continues, and the fusion engine uses it alone. | The simulator shows the switch to sensor-only mode when the microphone is disconnected. The reverse case and Android integration are pending. | In progress |

### 6.5 Non-Functional Testing

Every non-functional requirement has one test. Targets are copied from Table 3.5. Where the target is not fixed yet, the row says when it will be set. Table 6.5 lists them.

**Table 6.5.** Non-functional test cases

| **NF** **test ID** | **Related** **NFR** | **Method and** **environment** | **Target** | **Observed result** | **Status** |
|---|---|---|---|---|---|
| NF-01 | NFR-1 | Instrumented build, timestamps at sensor event and delivery, mid-range phone | Below 20 ms per window | To be filled after execution | Planned |
| NF-02 | NFR-2 | TensorFlow Lite benchmark on a mid-range phone | Below 30 ms per window | To be filled after execution | Planned |
| NF-03 | NFR-3 | TensorFlow Lite benchmark of the camera model on a mid-range phone | Below 500 ms | To be filled after execution | Planned |
| NF-04 | NFR-4 | Staged scenarios during end-to-end testing | Set after integration testing | To be filled after execution | Planned |
| NF-05 | NFR-5 | Android Battery Historian, three pipeline configurations on three device tiers | Set after the battery benchmark | To be filled after execution | Planned |
| NF-06 | NFR-6 | 5-fold subject-disjoint cross-validation of the motion model | Set after cross-validation | To be filled after execution | Planned |
| NF-07 | NFR-7 | 5-fold speaker-stratified cross-validation of the audio model | Set after cross-validation | Frozen baseline with a small head: macro-F1 75.38% with a standard deviation of 1.38%, pooled Distress recall 66.18%. Fine-tuned stages are pending. | In progress |
| NF-08 | NFR-8 | Walk test across the geofence boundary with a logged status | Up to 60 seconds of lag | To be filled after execution | Planned |
| NF-09 | NFR-9 | Ablation study on the identical held-out set | At least 60% relative reduction between (c) and (d) | To be filled after execution | Planned |
| NF-10 | NFR-10 | Push delivery blocked, time to SMS measured | SMS after 60 seconds without acknowledge-ment | To be filled after execution | Planned |
| NF-11 | NFR-11 | SOS runs with the camera denied, busy and disabled | The SOS is sent in every run | To be filled after execution | Planned |
| NF-12 | NFR-12 | Audio capture blocked for a shorter and a longer time | Flag after 5 or more consecutive seconds | To be filled after execution | Planned |
| NF-13 | NFR-13 | Microphone disabled during monitoring | Motion scores keep reaching the fusion engine | To be filled after execution | Planned |
| NF-14 | NFR-14 | Location services switched off | Active monitoring continues | To be filled after execution | Planned |
| NF-15 | NFR-15 | Scenario testing with 10 to 15 volunteers | Set after the user scenario test | To be filled after execution | Planned |
| NF-16 | NFR-16 | Wrong and correct PINs in both stages | No wrong PIN cancels the alert | To be filled after execution | Planned |
| NF-17 | NFR-17 | API calls without a token and with an invalid token | Calls without a valid JWT are rejected | To be filled after execution | Planned |
| NF-18 | NFR-18 | Inspection of the heatmap schema and the dataset files | No personal identifiers are stored | To be filled after execution | Planned |
| NF-19 | NFR-19 | Network capture during a monitoring session | Only the 5-second clip inside an SOS leaves the phone | To be filled after execution | Planned |
| NF-20 | NFR-20 | File system inspection after a monitoring session | No audio or video files remain | To be filled after execution | Planned |
| NF-21 | NFR-21 | Test run logs of all modules | All module tests pass before each integration | 71 of 71 automated pytest tests of the audio pipeline pass. The other modules are not counted yet. | In progress |
| NF-22 | NFR-22 | Inspection of the build output | motion_ model.tflite and audio_ model.tflite exist as separate files | The audio model exists as shealert_e2e_audio_ fp16.tflite (8.46 MB). The motion model file does not exist yet. | In progress |
| NF-23 | NFR-23 | Device test matrix of Android 10, 12, 14 and three phone tiers | Core functions work in every cell | To be filled after execution | Planned |
| NF-24 | NFR-24 | One phone of each vendor with the screen locked | Monitoring continues on each vendor | To be filled after execution | Planned |
| NF-25 | NFR-25 | Evaluation on one held-out acoustic environment | Gap reported, no target fixed in advance | RealWorld-Urdu, 77 unconstrained smartphone recordings: 78.9% of aggressive or threatening clips are flagged as threats by the standalone TensorFlow Lite model. | In progress |

### 6.6 Test Summary and Defect Log

Table 6.6 counts the tests. A test is executed when it has a Pass or Fail result. A test is in progress when part of the evidence exists but the test is not complete, for example when automated tests cover it only in part. The pass rate is the number passed divided by the number executed.

<!-- page 122 -->

**Table 6.6.** Test summary

| **Test type** | **Planned** | **Executed** | **Passed** | **Failed** | **In progress** | **Pass rate** |
|---|---|---|---|---|---|---|
| Unit | 22 | 1 | 1 | 0 | 7 | 1 of 1 |
| Functional | 27 | 0 | 0 | 0 | 3 | Not started |
| Business rule | 12 | 0 | 0 | 0 | 0 | Not started |
| Integration | 11 | 0 | 0 | 0 | 2 | Not started |
| Non-functional | 25 | 0 | 0 | 0 | 4 | Not started |
| **Total** | **97** | **1** | **1** | **0** | **16** | **1 of 1** |

Table 6.7 is the defect log. It holds four findings so far. They are model results and wrong claims found in audits, not software faults, and they are logged because they changed the plan.

**Table 6.7.** Defect log

| **Defect** **ID** | **Description** | **Severity** | **Related** **test** | **Status** | **Resolution or rationale** |
|---|---|---|---|---|---|
| DEF-1 | End-to-end fine-tuning of YAMNet (Step 1B) did worse than the frozen baseline on Fold 2 (4,442 held-out clips). Distress recall fell from 70.34% to 53.48%, and false alarms on normal speech rose from 42.75% to 72.78%. | Medium | NF-07 | Open | The frozen baseline was better at every matched false-alarm rate and stays the reference model. Re-training is pending. |
| DEF-2 | The Tier 2 RMS limit of 8,000 discarded 92.0% to 95.3% of true distress clips in an audit of 1,306 real clips. | Medium | UT-09, BT-08 | Closed | Recalibrated to 1,500 with two-of-three voting (Table 3.3). Re-tested when UT-09 is run. |
| DEF-3 | A claim of better Urdu prosody from fine-tuning was based on 50 clips of one actor, because Fold 2 holds only Actor 2 of UrduSER. | Medium | NF-07 | Closed | The claim was withdrawn and is listed as a limitation. |
| DEF-4 | The reported parity of 0.00000000 between the TensorFlow Lite and Keras models came from a test on random noise. On 100 real clips the largest difference was 0.3581, with 99% agreement. | Low | UT-21 | Closed | The claim was corrected. On 50 held-out clips the end-to-end model agrees with Keras in 100% of the predictions. |

<!-- page 123 -->

### 6.7 Requirements Traceability Matrix

Table 6.8 traces each objective to its requirements, use cases, design elements and tests. Table 6.9 traces every functional requirement. The status Planned means that the item is designed and its test is planned, and that the build status is not yet confirmed. Built, tests passing and In progress follow the evidence in this document. For the audio and fusion items, In progress means that the Python implementation exists and its automated tests pass, and that integration in the Android app is pending. For FR-2.8 and FR-4.1 it means that data collection has started.

**Table 6.8.** Traceability from objectives

| **Objective** | **Requirements** | **Use cases** | **Design elements** | **Tests** |
|---|---|---|---|---|
| OB-1 | FR-2.1 to FR-2.8 | UC-3 | Fig. 4.16, ADR-6 | UT-05, FT-21, NF-06 |
| OB-2 | FR-3.0, FR-4.0 to FR-4.5 | UC-3 | Fig. 4.17, Table 4.11 | FT-23, FT-24, NF-07, NF-25 |
| OB-3 | FR-5.1 to FR-5.3 | UC-3 | Fig. 4.18, Algorithm 5.6 | UT-11, UT-13 |
| OB-4 | FR-6.1 to FR-6.4 | UC-4 | Fig. 4.7, ADR-9 | FT-06 to FT-09, FT-25, NF-09 |
| OB-5 | FR-3.0, FR-3.4 | UC-3 | ADR-5, Fig. 4.8 | NF-05 |
| OB-6 | FR-8.1 to FR-8.5, FR-9.1 to FR-9.7 | UC-1 to UC-8 | Fig. 4.1 | IT-01 to IT-11, NF-04 |
| OB-7 | FR-5.5, FR-7.2 | UC-3 | Fig. 4.15 | FT-25, FT-27 |

**Table 6.9.** Traceability of the functional requirements

| **FR ID** | **Source** | **Design element** | **Implementation** **component** | **Test case ID** | **Status** |
|---|---|---|---|---|---|
| FR-1.1 | Scope document, M1 | Algorithm 5.1; Fig. 4.3 | Motion pipeline (Kotlin foreground service) | IT-01 | Planned |
| FR-1.2 | Scope document, M1 | Algorithm 5.1; Fig. 4.3 | Motion pipeline (Kotlin foreground service) | UT-01 | Planned |
| FR-1.3 | Scope document, M1 | Algorithm 5.1; Fig. 4.3 | Motion pipeline (Kotlin foreground service) | UT-02 | Planned |
| FR-1.4 | Scope document, M1 | Algorithm 5.1; Fig. 4.3 | Motion pipeline (Kotlin foreground service) | IT-01, NF-01 | Planned |
| FR-1.5 | Scope document, M1 | Algorithm 5.1; DES-6 | Motion pipeline (Kotlin foreground service) | UT-03, IT-11 | Planned |
| FR-2.1 | Scope M2; panel comment 1 | Fig. 4.16; Table 4.11; ADR-6 | Motion LSTM and TFLite model | IT-01, NF-06 | Planned |
| FR-2.2 | Scope document, M2 | Fig. 4.16; Table 4.11; ADR-6 | Motion LSTM and TFLite model | UT-04 | Planned |
| FR-2.3 | Scope M2; panel comment 3 | Fig. 4.16; Table 4.11; ADR-6 | Motion LSTM and TFLite model | UT-05, UT-06, BT-07, NF-06 | Planned |
| FR-2.4 | Scope document, M2 | Fig. 4.16; Table 4.11; ADR-6 | Motion LSTM and TFLite model | NF-02 | Planned |
| FR-2.5 | Scope document, M2 | Fig. 4.16; Table 4.11; ADR-6 | Motion LSTM and TFLite model | FT-19, IT-11, NF-13 | Planned |
| FR-2.6 | Scope document, M2 | Fig. 4.16; Table 4.11; ADR-6 | Motion LSTM and TFLite model | FT-20 | Planned |
| FR-2.7 | Scope document, M2 | Fig. 4.16; Table 4.11; ADR-6 | Motion LSTM and TFLite model | FT-21 | Planned |
| FR-2.8 | Scope document, M2 | Fig. 4.16; Table 4.11; ADR-6 | Motion LSTM and TFLite model | FT-22 | In progress |
| FR-3.0 | Scope M3; panel comment 4 | Algorithm 5.2; ADR-5 | Audio cascade (Kotlin foreground service) | UT-07, FT-25 | In progress |
| FR-3.1 | Scope document, M3 | Fig. 4.2; CON-10 | Audio cascade (Kotlin foreground service) | IT-10, NF-23 | Planned |
| FR-3.2 | Scope document, M3 | Algorithm 5.3; Fig. 4.8 | Audio cascade (Kotlin foreground service) | UT-08, IT-02 | In progress |
| FR-3.3 | Scope document, M3 | Algorithm 5.3; Fig. 4.8 | Audio cascade (Kotlin foreground service) | UT-09, BT-08, IT-02 | In progress |
| FR-3.4 | Scope document, M3 | Algorithm 5.3; ADR-1, ADR-5 | Audio cascade (Kotlin foreground service) | IT-02, NF-05 | In progress |
| FR-3.5 | Scope document, M3 | DES-5 | Audio cascade (Kotlin foreground service) | UT-10, NF-12 | In progress |
| FR-3.6 | Scope document, M3 | ADR-8; Algorithm 5.3 | Audio cascade (Kotlin foreground service) | FT-04, FT-18, BT-02 | Planned |
| FR-4.0 | Scope M4; panel comment 2 | Fig. 4.15; Table 4.11 | Audio data and training pipeline (Python), TFLite model | FT-24 | Built, tests passing |
| FR-4.1 | Scope M4; panel comment 2 | Fig. 4.15; Table 4.11 | Audio data and training pipeline (Python), TFLite model | FT-23, BT-10, BT-11 | In progress |
| FR-4.2 | Scope M4; panel comment 2 | Fig. 4.15; Table 4.11 | Audio data and training pipeline (Python), TFLite model | FT-24 | Built, tests passing |
| FR-4.3 | Scope document, M4 | Fig. 4.15; Table 4.11 | Audio data and training pipeline (Python), TFLite model | UT-21 | In progress |
| FR-4.4 | Scope M4; panel comment 3 | Algorithm 5.4; Fig. 4.17 | Audio data and training pipeline (Python), TFLite model | NF-07, NF-25, BT-07 | In progress |
| FR-4.5 | Scope document, M4 | Fig. 4.17; Table 4.12 | Audio data and training pipeline (Python), TFLite model | FT-26, NF-22 | In progress |
| FR-5.1 | Scope document, M5 | Fig. 4.18; Algorithm 5.5; ADR-2 | Fusion engine | UT-11, UT-12 | In progress |
| FR-5.2 | Scope document, M5 | Fig. 4.18; Algorithm 5.5 | Fusion engine | UT-22 | In progress |
| FR-5.3 | Scope document, M5 | Algorithm 5.6 | Fusion engine | UT-13 | In progress |
| FR-5.4 | Scope document, M5 | Table 4.5 | Fusion engine | BT-12, IT-09 | In progress |
| FR-5.5 | Scope document, M5 | Fig. 4.15; Table 4.11 | Fusion engine | FT-25 | Planned |
| FR-6.1 | Scope document, M6 | Fig. 4.7; Algorithm 5.7; ADR-9 | Confirmation window (Flutter and Kotlin) | FT-06 | Planned |
| FR-6.2 | Scope document, M6 | Fig. 4.7; Algorithm 5.7; ADR-9 | Confirmation window (Flutter and Kotlin) | FT-07 | Planned |
| FR-6.3 | Scope document, M6 | Fig. 4.7; Algorithm 5.7; ADR-9 | Confirmation window (Flutter and Kotlin) | UT-14, FT-08, FT-09, BT-04, NF-16 | Planned |
| FR-6.4 | Scope document, M6 | Fig. 4.7; Algorithm 5.7; ADR-9 | Confirmation window (Flutter and Kotlin) | FT-25, NF-09 | Planned |
| FR-6.5 | Scope document, M6 | Fig. 4.7; Algorithm 5.7; ADR-9 | Confirmation window (Flutter and Kotlin) | NF-15 | Planned |
| FR-7.1 | Scope document, M7 | Fig. 4.6; DES-8 | Camera check (TFLite) | IT-04 | Planned |
| FR-7.2 | Scope document, M7 | Fig. 4.6; DES-8 | Camera check (TFLite) | FT-27 | Planned |
| FR-7.3 | Scope document, M7 | Fig. 4.6; DES-8 | Camera check (TFLite) | FT-11, BT-03, NF-11 | Planned |
| FR-7.4 | Scope document, M7 | Fig. 4.6; DES-8 | Camera check (TFLite) | NF-03 | Planned |
| FR-8.1 | Scope document, M8 | Fig. 4.6; Algorithm 5.8; ADR-3 | Alert packager, push and SMS senders, FastAPI backend | FT-10, IT-04 | Planned |
| FR-8.2 | Scope document, M8 | Fig. 4.6; Algorithm 5.8; ADR-3 | Alert packager, push and SMS senders, FastAPI backend | FT-13, IT-05 | Planned |
| FR-8.3 | Scope document, M8 | Fig. 4.6; Algorithm 5.8; ADR-3 | Alert packager, push and SMS senders, FastAPI backend | UT-17, FT-12, IT-06, BT-05, NF-10 | Planned |
| FR-8.4 | Scope document, M8 | Table 5.3; DES-2 | Alert packager, push and SMS senders, FastAPI backend | UT-20, IT-07, NF-17 | Planned |
| FR-8.5 | Scope document, M8 | Fig. 4.6; Algorithm 5.8; ADR-3 | Alert packager, push and SMS senders, FastAPI backend | UT-18, FT-01, BT-01 | Planned |
| FR-9.1 | Scope document, M9 | Table 4.7; Fig. 4.14 | Flutter app | FT-01, UT-16, FT-02 | Planned |
| FR-9.2 | Scope document, M9 | Table 4.7; Fig. 4.14 | Flutter app | FT-05 | Planned |
| FR-9.3 | Scope document, M9 | Table 4.7; Fig. 4.14 | Flutter app | FT-15, IT-09 | In progress |
| FR-9.4 | Scope document, M9 | DES-10 | Flutter app | FT-17 | Planned |
| FR-9.5 | Scope document, M9 | Table 4.7; Fig. 4.14 | Flutter app | FT-14, IT-09 | Planned |
| FR-9.6 | Scope document, M9 | Fig. 4.9; DES-3 | Flutter app | UT-19, FT-16, BT-10 | Planned |
| FR-9.7 | Scope document, M9 | Table 4.7; ADR-8 | Flutter app | UT-15, FT-03, FT-04, BT-06 | Planned |

### Data Provenance and Evaluation

This section records where the data comes from, how it is split, and how the models are evaluated, so that the results can be reproduced and checked for leakage. Fig. 6.1 shows the path from the sources to the final test. Table 6.10 lists every dataset. Table 6.11 gives the evaluation protocol, and Table 6.12 gives the results that exist so far.

*Figure text (extracted from the diagram, layout approximate):*

```text
Split
Sources
public Record Preprocess subject or Models Evaluate
datasets origin, licence, fitted on speaker baselines per-class F1,
training groups, and proposed
and original version OOD gap
data only 5 folds, models
recordings
OOD set
Held-out fusion set Final test and ablation
weights and ROC thresh- one identical test set
old, never used for training for all conditions

```

**Fig. 6.1.** Data provenance and evaluation path

**Table 6.10.** Datasets, licences and split policy

| **Dataset** | **Size** | **Licence** | **Role** | **Split policy and leakage** **rule** |
|---|---|---|---|---|
| UCI HAR | 30 subjects, six daily | Not yet | Motion class | Split by subject, 5 folds. No |
| [16] | activities | recorded | Normal Activity | subject in training and test (BR-9). |
| WISDM [21] | Not yet recorded | Not yet recorded | Motion class Normal Activity | Split by subject, 5 folds. |
| MobiAct [11] | 66 subjects, four fall types and eleven daily activity types | Not yet recorded | Fall/Collapse, and dynamic activities for Forced Movement | Split by subject, 5 folds. |
| UniMiB SHAR [17] | 11,771 samples from 30 subjects, eight fall types and nine daily activity types | Not yet recorded | Fall/Collapse | Split by subject, 5 folds. |
| Volunteer motion data | Six male volunteers (S01 to S06). Planned 324 recordings: 144 Normal, 90 Struggle and 90 Forced Movement, recorded with phyphox | Own data, volunteers agreed to take part | Normal Activity, Struggle/ Resistance and Forced Movement | Leave-one-subject-out: five volunteers train and the sixth tests, repeated for every volunteer. No public release is planned in the scope document. |
| UrduSER [19] | 3,500 clips from 10 actors, about 1,500 relevant | CC BY 4.0 | Urdu emotional speech, Stage 1 | Speaker groups kept apart in the folds. |
| UrduSpeech [20] | US-Std split of 59.2 hours, about 2,000 to 3,000 relevant clips | CC BY 4.0 | Urdu naturalistic speech, Stage 1 | Speaker groups kept apart in the folds. |
| URDU-Dataset-master | Not yet recorded | Not yet recorded | Urdu speech, Stage 1 | Speaker groups kept apart in the folds. |
| SEMOUR [15] | 15,040 clips from 8 actors, about 5,640 relevant | Non-commercial research | Studio-quality Urdu speech, Stage 1 | Speaker groups kept apart. Not released. |
| CREMA-D [8] | 7,442 clips from 91 actors, about 2,400 fear and anger clips | CC BY-SA 4.0 | Cross-lingual anchor, Stage 1 | Speaker groups kept apart. |
| RAVDESS [13] | About 200 angry and fearful clips | CC BY-NC 4.0 | Cross-lingual anchor, Stage 1 | Speaker groups kept apart. |
| AudioSet scream subset [7] | About 600 to 800 clips | Not yet recorded | Distress sounds without words | Source groups kept apart. |
| ESC-50 [9] and Urban-Sound8K [18] | About 800 clips together | Not yet recorded | Normal ambient sounds | Source groups kept apart. |
| RealWorld-Urdu (OOD set) | 77 unconstrained smartphone recordings | Not yet recorded | Out-of-distribution test only | Never used for training or tuning. |
| Original Urdu recordings | Planned 800 to 1,000 clips from 20 to 30 volunteers in six environments. About 700 recordings from women are collected so far with a web app deployed on Railway, and men are to be added | CC BY 4.0 on release | Stage 2 training and the unseen-environment test | Speaker groups kept apart. One environment is held out. |
| Consolidated audio corpus | 22,368 clips outside the OOD set: Distress 7,474 (33.41%), Aggression 6,633 (29.65%) and Normal 8,261 (36.93%), plus 77 OOD clips | Follows each source | Training and evaluation of the audio model | Five folds of 4,458 or 4,459 clips (seed 11) with the same class shares, every non-OOD dataset in every fold, and zero shared groups. |

The planned corpus size in the scope document was about 14,000 to 16,000 clips before augmentation. The consolidated corpus is larger, because it keeps all vocal and dialogue clips of the speech datasets (21,568 clips) and adds 800 ambient clips (640 from UrbanSound8K and 160 from ESC-50), which keeps Normal below the 40% limit. External clips passed a quality gate of at least 0.3 seconds, an SNR of at least 3.0 dB and a clipping limit of 0.1%, and the scream datasets are exempt from the clipping check. In total 1,692 clips were rejected, and the exemption recovered 688 screams. The stricter rules of BR-13 apply to the original recordings. _To be confirmed._

**Table 6.11.** Evaluation protocol and reproducibility record

| **Item** | **Record** |
|---|---|
| Splits | Motion: subject-disjoint, 5 folds for the public datasets, and leave-one-subject-out for the six volunteers. Audio: speaker-stratified, 5 folds, and one out-of-distribution set from an acoustic environment never seen in training. Group leakage is checked by an automatic test (UT-05, UT-06). |
| Class balance | The five audio folds have the same class shares and sizes within 0.02%. _To be_ _confirmed._ |
| Preprocessing | The normalisation values of the motion data are computed on training data only (FR-1.3). Audio preprocessing is the noise cancellation stage followed by feature extraction. Augmentation is applied to original training clips only (BR-16). |
| Dataset versions | UrduSER is Version 3 of the Mendeley Data record. UrduSpeech uses the US-Std split. _To be confirmed._ |
| Known caveats | UrduSpeech labels are mapped by keywords from machine-generated emotion transcripts and were not checked by listening: 221 of 1,207 Distress clips match only the word anxious. Fold 2 holds only one actor of UrduSER (50 Distress clips), so claims about Urdu prosody from that fold are not valid. Latency was measured on a laptop CPU, not on an Android phone. |
| Baselines | Motion: LSTM autoencoder [31], for the ablation only. Audio: YAMNet with frozen weights and a small head. |
| Metrics | Per-class F1 as mean and standard deviation over folds, Distress recall for the audio model, the confusion matrix, and the ROC curve of the fused score [14]. |
| Final test protocol | The weights and the ROC threshold are chosen on a held-out fusion set. The ablation study then runs conditions (a) to (f) on one identical test set that was not used for any tuning (FR-5.5). |

**Table 6.12.** Evaluation results available so far

| **Item** | **Result** |
|---|---|
| Audio, Stage 1 frozen-embedding baseline | 5-fold macro-F1 of 75.38% with a standard deviation of 1.38% (the first run gave 75.91% with 1.93%). Pooled out-of-fold macro-F1 of 75.40%. Pooled Distress recall of 66.18%. False threat alarms on normal speech: 19.82%. |
| Audio, recall by source | Distress recall: UrduSER 37.80%, UrduSpeech 46.56%, AudioSet scream 92.65%. Aggression recall: UrduSpeech 51.51%, RAVDESS 44.79%. |
| Audio, end-to-end fine-tuning (Step 1B, Fold 2) | Worse than the frozen baseline on 4,442 held-out clips. Distress recall 70.34% to 53.48%, normal speech false alarms 42.75% to 72.78%, binary threat ROC-AUC 0.7584 to 0.6028. The baseline was better at every matched false-alarm rate (DEF-1). |
| Audio, out-of-distribution test | On RealWorld-Urdu (77 recordings), 78.9% of aggressive or threatening clips were flagged as threats by the standalone TensorFlow Lite model. |
| Audio, ROC analysis (Fold 2 validation) | Precision 71.6%, sensitivity 77.3%, F1-score 74.3%, precision-recall AUC 0.7087. The three modes use the thresholds 0.65 (Safe), 0.50 (Standard) and 0.35 (Aggressive). |
| Audio, deployment size and speed | The end-to-end FP16 model is 8.46 MB. The mean time on a laptop CPU is 13.06 ms (95th percentile 14.21 ms) on 50 held-out clips. Android timing is not measured yet. |
| Audio, Stage 2 and the unseen environment | The Stage 2 training script is tested in a dry run. It waits for the field recordings. No Stage 2 result yet. |
| Motion model | Data collection has started. No model result is reported in this version. |
| Fusion, ablation and battery | The fusion engine passes five simulated scenarios in Python. The ablation study and the battery test have no result yet. |

<!-- page 131 -->

### 6.8 Conclusion, Limitations and Future Enhancements

#### Conclusion

This document defines SheAlert as a passive Android safety system that joins motion and Urdu-aware audio, gives the user two chances to cancel, and then sends an SOS with an SMS fallback. It contains 52 functional requirements, 17 business rules and 25 non-functional requirements. It also contains the design models, the algorithms, the REST API and a test plan with 97 planned tests. The audio data pipeline, the cascade, the noise cancellation, the fusion engine and the ROC analysis exist as tested Python code, and 71 of 71 automated tests pass. Kotlin classes for the app were handed over. The audio baseline gives a macro-F1 of 75.38% with a standard deviation of 1.38%, and the Tier 2 limit was corrected after an audit. Original audio and motion recordings are being collected.

The system as a whole is not yet integrated in the Android app and not yet tested. Table 6.13 states how far each objective has come.

**Table 6.13.** Status of the objectives

| **Objective** | **Status** | **Evidence** |
|---|---|---|
| OB-1 | In progress | Volunteer data collection has started with six male volunteers. No motion model result is reported. |
| OB-2 | In progress | Corpus consolidated, the frozen baseline and an out-of-distribution test done, and original recordings under way. Stage 2 and the final model are pending. |
| OB-3 | In progress | The late fusion engine and the ROC analysis script exist in Python and are tested. The final threshold and the ROC figures for the thesis are pending. |
| OB-4 | Planned | Design, state diagram and test plan are complete. |
| OB-5 | Planned | The three configurations and the benchmark method are defined. |
| OB-6 | Planned | The architecture, interfaces and integration tests are defined. |
| OB-7 | Planned | The six ablation conditions are defined. |

<!-- page 132 -->

#### Limitations

Table 6.14 restates the limitations LM-1 to LM-11 of the scope document in plain words. They are known limits of the project, not hidden faults.

**Table 6.14.** Limitations in plain words

| **ID** | **Limitation** | **What it means for the result** |
|---|---|---|
| LM-1 | The app works on Android only. | iOS users cannot use it. |
| LM-2 | Phone vendors handle background microphone use in different ways. | On some phones monitoring may stop unless the user whitelists the app. |
| LM-3 | The struggle data is acted out by volunteers on campus. | Results may not carry over to real assaults, and the claims are kept narrow. |
| LM-4 | The camera check is optional. | The system must work well without it. |
| LM-5 | All AI runs on the phone. | Speed and accuracy depend on the phone. |
| LM-6 | The app is a research prototype with no certification. | It must not be sold or described as a certified safety device. |
| LM-7 | Indoor and city GPS is not exact. | The position in an SOS can be rough. |
| LM-8 | The home geofence can be late by up to 60 seconds. | Monitoring may start or stop a little late near home. |
| LM-9 | Constant monitoring is expected to use more battery than an idle app. | The battery cost is measured before any figure is stated. |
| LM-10 | Noise cancellation works best on steady noise. | Fast-changing sounds can lower accuracy. |
| LM-11 | SEMOUR is for non-commercial research. | Its clips are not part of the public dataset release. |

Two limits come from the data. The motion volunteers are six men, because women volunteers were hard to arrange, so the motion results describe that group only. The audio models were trained mostly on acted or machine-labelled Urdu speech, as described in the caveats of Table 6.11. Some work is incomplete and will be finished before the defence: the integration of the modules, the motion model results, the fine-tuned audio stages, the battery benchmark and all tests except the ones noted above. Other items are deliberate boundaries and are not unfinished work: iOS, web interfaces, server-side AI, live video streaming, local storage of audio or video during normal monitoring, and clinical or legal certification.

<!-- page 133 -->

#### Future Enhancements

Four extensions are realistic. First, an iOS version could be studied if Apple allows enough background access. Second, newer audio models such as AST and BEATs could be tested if phone hardware allows their cost. Third, more volunteers and more places would test how well the models carry over, and distress calls in other Pakistani languages could be added. Fourth, a wearable device could add a second motion source that stays on the body.

### Chapter Summary

The test plan has 97 tests across five types, and each requirement is traced to design and test. One unit test has been run and passed, two items are in progress, and the rest are Planned with their actual results left open. Two findings are in the defect log. The datasets, their licences and the evaluation protocol are recorded, and the audio baseline results are reported as they are. The conclusion states that the design and the test plan are complete, that the audio data pipeline and baseline exist, and that integration and most testing remain.

<!-- page 134 -->

## References

- [1] D. Chand and S. Paul, “A review on women safety mobile applications,” _Int. J. Comput. Appl._ , vol. 129, no. 14, pp. 37–40, 2015.

- [2] R. S. Yarrabothu and B. Thota, “Abhaya: an Android app for the safety of women,” in _Proc. IEEE Annu. India Conf. (INDICON)_ , 2015.

- [3] M. J. Bovin, S. Jager-Hyman, S. D. Gold, B. P. Marx, and D. M. Sloan, “Tonic immobility mediates the influence of peritraumatic fear and perceived inescapability on posttraumatic stress symptom severity among sexual assault survivors,” _J. Trauma. Stress_ , vol. 21, no. 4, pp. 402–409, 2008.

- [4] A. Möller, H. P. Söndergaard, and L. Helström, “Tonic immobility during sexual assault: a common reaction predicting post-traumatic stress disorder and severe depression,” _Acta Obstet. Gynecol. Scand._ , vol. 96, no. 8, pp. 932–938, 2017.

- [5] ISO/IEC/IEEE, “Systems and software engineering: life cycle processes: requirements engineering.” ISO/IEC/IEEE Std 29148:2018, 2018.

- [6] IEEE, “IEEE standard for information technology: Systems design: Software design descriptions.” IEEE Std 1016-2009, 2009.

- [7] J. F. Gemmeke, D. P. W. Ellis, D. Freedman, A. Jansen, W. Lawrence, R. C. Moore, M. Plakal, and M. Ritter, “Audio Set: an ontology and human-labeled dataset for audio events,” in _Proc. IEEE Int. Conf. Acoust., Speech Signal Process. (ICASSP)_ , pp. 776–780, 2017.

- [8] H. Cao, D. G. Cooper, M. K. Keutmann, R. C. Gur, A. Nenkova, and R. Verma, “CREMA-D: crowd-sourced emotional multimodal actors dataset,” _IEEE Trans. Affect. Comput._ , vol. 5, no. 4, pp. 377–390, 2014.

- [9] K. J. Piczak, “ESC: dataset for environmental sound classification,” in _Proc. 23rd ACM Int. Conf. Multimedia_ , pp. 1015–1018, 2015.

- [10] S. Hochreiter and J. Schmidhuber, “Long short-term memory,” _Neural Comput._ , vol. 9, no. 8, pp. 1735–1780, 1997.

- [11] C. Chatzaki, M. Pediaditis, G. Vavoulas, and M. Tsiknakis, “Human daily activity and fall recognition using a smartphone’s acceleration sensor,” in _Proc. Int. Conf. ICT for Ageing Well and e-Health (ICT4AWE)_ , 2017.

- [12] M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, “MobileNetV2: inverted residuals and linear bottlenecks,” in _Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)_ , 2018.

- [13] S. R. Livingstone and F. A. Russo, “The Ryerson audio-visual database of emotional speech and song (RAVDESS),” _PLOS ONE_ , vol. 13, no. 5, p. e0196391, 2018.

- [14] T. Fawcett, “An introduction to ROC analysis,” _Pattern Recognit. Lett._ , vol. 27, no. 8, pp. 861–874, 2006.

<!-- page 135 -->

- [15] N. Zaheer, O. U. Ahmad, A. Ahmed, M. S. Khan, and M. Shabbir, “SEMOUR: a scripted emotional speech repository for Urdu.” arXiv:2105.08957, 2021.

- [16] D. Anguita, A. Ghio, L. Oneto, X. Parra, and J. L. Reyes-Ortiz, “A public domain dataset for human activity recognition using smartphones,” in _Proc. Eur. Symp. Artif. Neural Netw. (ESANN)_ , 2013.

- [17] D. Micucci, M. Mobilio, and P. Napoletano, “UniMiB SHAR: a dataset for human activity recognition using acceleration data from smartphones,” _Appl. Sci._ , vol. 7, no. 10, p. 1101, 2017.

- [18] J. Salamon, C. Jacoby, and J. P. Bello, “A dataset and taxonomy for urban sound research,” in _Proc. 22nd ACM Int. Conf. Multimedia_ , pp. 1041–1044, 2014.

- [19] M. Z. Akhtar, R. Jahangir, and Q. U. Ain, “UrduSER: a dataset for Urdu speech emotion recognition.” Mendeley Data, Version 3, doi: 10.17632/jcpfjnk5c2.3, 2024.

- [20] O. Attia _et al._ , “UrduSpeech: a large-scale multi-domain Urdu speech corpus.” arXiv:2605.17846, 2026.

- [21] J. R. Kwapisz, G. M. Weiss, and S. A. Moore, “Activity recognition using cell phone accelerometers,” _ACM SIGKDD Explor. Newsl._ , vol. 12, no. 2, pp. 74–82, 2011.

- [22] Google, “YAMNet: an audio event classifier.” Internet: https://tfhub.dev/google/yamnet/1 , 2019. Accessed: 2024.

- [23] S. Hershey _et al._ , “CNN architectures for large-scale audio classification,” in _Proc. IEEE Int. Conf. Acoust., Speech Signal Process. (ICASSP)_ , pp. 131–135, 2017.

- [24] N. D. Lane, S. Bhattacharya, P. Georgiev, C. Forlivesi, L. Jiao, L. Qendro, and F. Kawsar, “DeepX: a software accelerator for low-power deep learning inference on mobile devices,” in _Proc. ACM/IEEE Int. Conf. Inf. Process. Sensor Netw. (IPSN)_ , 2016.

- [25] A. Kumar and A. Lenin Fred, “A survey on Indian women safety mobile applications,” _Int. J. Pure Appl. Math._ , vol. 118, no. 20, pp. 2495–2502, 2018.

- [26] Pakistan Bureau of Statistics, “7th population and housing census 2023.” Internet: https://www. pbs.gov.pk/ , 2023. Accessed: 2024.

- [27] Android Developers, “Foreground services: microphone type.” Internet: https://developer. android.com/guide/components/foreground-services , 2024. Accessed: 2024.

- [28] I. Sommerville, _Software Engineering_ . Harlow, U.K.: Pearson, 10th ed., 2016.

- [29] P. K. Atrey, M. A. Hossain, A. El Saddik, and M. S. Kankanhalli, “Multimodal fusion for multimedia analysis: a survey,” _Multimedia Systems_ , vol. 16, no. 6, pp. 345–379, 2010.

- [30] T. Baltrušaitis, C. Ahuja, and L.-P. Morency, “Multimodal machine learning: a survey and taxonomy,” _IEEE Trans. Pattern Anal. Mach. Intell._ , vol. 41, no. 2, pp. 423–443, 2019.

- [31] P. Malhotra, A. Ramakrishnan, G. Anand, L. Vig, P. Agarwal, and G. Shroff, “LSTM-based encoder-decoder for multi-sensor anomaly detection,” in _ICML Anomaly Detection Workshop_ , 2016.

<!-- page 136 -->

## Appendix A: Use Case List

Table A.1 lists the eight use cases with their actors, priority and the functional requirements they use. The full specifications are in Section 3.2.1.

**Table A.1.** Use case list

| **ID** | **Name** | **Actors** | **Priority** | **Related requirements** |
|---|---|---|---|---|
| UC-1 | Register Emergency Contacts | Primary user | High | FR-8.5, FR-9.1 |
| UC-2 | Set Home Geofence | Primary user, location service | High | FR-3.6, FR-9.7 |
| UC-3 | Monitor Passively | Primary user, sensors, microphone | High | FR-1.1 to FR-5.3 |
| UC-4 | Confirm Safety (Cancel with PIN) | Primary user | High | FR-6.1 to FR-6.3 |
| UC-5 | Send SOS | Emergency contacts, primary user | High | FR-7.1, FR-7.3, FR-8.1 to FR-8.3 |
| UC-6 | Give Post-Event Feedback | Primary user | Medium | FR-5.4, FR-9.5 |
| UC-7 | View Incident Heatmap | Primary user, backend | Low | FR-9.6 |
| UC-8 | Change Sensitivity Mode | Primary user | Medium | FR-5.3, FR-9.3 |

<!-- page 137 -->

## Appendix B: Glossary

Table B.1 adds the terms that are not explained in Section 1.4. It also gives the meaning of the Urdu distress phrases.

**Table B.1.** Additional glossary

| **Term** Acknowledgement | **Meaning** The one-tap reply of an emergency contact that shows the alert was seen. |
|---|---|
| Augmentation | Making changed copies of training clips, for example with added noise, to reduce overfitting. |
| Bachao | Urdu for “save me”. |
| Choro mujhe | Urdu for “let me go”. |
| Confusion matrix | A table that shows which classes a model mixes up. |
| Embedding | A list of numbers that a model uses to describe an input, here 1,024 numbers for each audio patch. |
| Epoch | One full pass of the training data through a model. |
| Fine-tuning | Training a pretrained model a little more on new data. |
| Fold | One part of the data in cross-validation. |
| Frozen baseline | A model in which the pretrained part is not changed and only a small head is trained. |
| Generalisation gap | The drop in score between data like the training data and data from a new situation. |
| Head | The small final part of a model that makes the class decision. |
| Hyperparameter | A setting chosen before training, such as the learning rate. |
| Latency | The time between an input and the result. |
| Macro-F1 | The average of the F1-scores of all classes, counting each class equally. |
| Madad karo | Urdu for “help me”. |
| Overfitting | When a model learns the training data too closely and does badly on new data. |
| Payload | The data sent in one alert: position, audio clip and optional snapshot. |
| Precision | Of all alerts the model raised, the share that were real. |
| Recall | Of all real events, the share the model found. |
| Rolling buffer | A short memory area that always holds the last few seconds of audio and drops the oldest. |
| Softmax | A final step that turns model outputs into probabilities that add up to 1. |
| Speaker-stratified | A split that keeps all clips of one speaker in the same fold. |
| Transfer learning | Using a model trained on one task as the start for another task. |

<!-- page 138 -->

## Appendix C: Items To Be Confirmed

This list gives every point that is marked To be confirmed in the document. These points depend on facts of the project that the team confirms during implementation.

| **ID** | **Location** | **What is missing** |
|---|---|---|
| **1** | Front matter | add any comments from the scope presentation and the action taken |
| **2** | 2.3 | exact device models used for each tier |
| **3** | 2.4 | hosting provider and location of the backend |
| **4** | 2.4 | exact test devices for the budget, mid-range and flagship tiers |
| **5** | 2.5 | number of women interviewed and a summary of their answers |
| **6** | 4.7 | actual completion status of each phase |
| **7** | 4.8 | training hardware and framework versions |
| **8** | 4.8 | status of the LSTM training |
| **9** | 5.1 | confirm which motion and app algorithms are already implemented |
| **10** | 5.1 | frame length, hop, over-subtraction factor_α_ and spectral floor_β_ |
| **11** | 5.2 | exact version numbers of the libraries and SDKs in the final build |
| **12** | 5.3 | status of the FastAPI backend and which endpoints exist |
| **13** | 5.4 | status of the Flutter app and which screens are implemented |
| **14** | 5.5 | exact test devices |
| **15** | 5.5 | whether a separate staging backend is used |
| **16** | 5.5 | hosting provider and location of the backend |
| **17** | 5.5 | server software, operating system and host |
| **18** | 5.5 | whether a CI/CD pipeline is used and how releases are built |
| **19** | 5.5 | backup method of the backend data |
| **20** | 6.2 | whether written consent forms were signed |
| **21** | 6.7 | clip count of each source inside the 22,368-clip corpus, and the licences and sizes not yet recorded in the table |
| **22** | 6.7 | class balance of the motion data |
| **23** | 6.7 | versions of the other datasets, random seeds, hyperparameters and training settings |

<!-- page 139 -->

## Appendix D: Sample Test Data

This appendix gives the exact inputs and expected values for tests that need them. The values are designed for the tests. They are not measurements.

Table D.1 gives the input of UT-01. The sample numbers run from 1 to 300 and the first axis carries the sample number, so that a window can be recognised by its first value.

**Table D.1.** Sample input and expected windows for UT-01

| **Window** | **First sample number** | **Last sample number** | **Samples shared with** |
|---|---|---|---|
| **the next** | | | |
| 1 | 1 | 100 | 50 |
| 2 | 51 | 150 | 50 |
| 3 | 101 | 200 | 50 |
| 4 | 151 | 250 | 50 |
| 5 | 201 | 300 | none |

Table D.2 gives the Tier 2 cases of UT-09 and BT-08. The limits are RMS above 1,500, pitch above 300 Hz and ZCR above 0.3. Two of three conditions must hold.

**Table D.2.** Sample cases for the Tier 2 rule

| **Case** | **RMS** | **Pitch (Hz)** | **ZCR** | **Conditions true** | **Expected result** |
|---|---|---|---|---|---|
| 1 | 1,500 | 300 | 0.30 | 0 | Reject |
| 2 | 1,501 | 300 | 0.30 | 1 | Reject |
| 3 | 1,501 | 301 | 0.30 | 2 | Pass |
| 4 | 1,500 | 301 | 0.31 | 2 | Pass |
| 5 | 1,501 | 301 | 0.31 | 3 | Pass |
| 6 | 1,400 | 250 | 0.20 | 0 | Reject |

Table D.3 gives the input of UT-13. The labels are 1 for a real event and 0 for a normal case. There are three of each. The area under the ROC curve must be 8/9, about 0.889.

<!-- page 140 -->

**Table D.3.** Sample ROC data for UT-13

| **Score** | **Label** | **TP** | **FP** | **False positive** | **True positive** | **Threshold** |
|---|---|---|---|---|---|---|
| **rate** | **rate** | | | | | |
| 0.90 | 1 | 1 | 0 | 0 | 1/3 | 0.90 |
| 0.80 | 1 | 2 | 0 | 0 | 2/3 | 0.80 |
| 0.70 | 0 | 2 | 1 | 1/3 | 2/3 | 0.70 |
| 0.60 | 1 | 3 | 1 | 1/3 | 1 | 0.60 |
| 0.55 | 0 | 3 | 2 | 2/3 | 1 | 0.55 |
| 0.40 | 0 | 3 | 3 | 1 | 1 | 0.40 |

Table D.4 gives the boundary cases for the PIN, the geofence radius, the microphone gap and the SMS timer.

**Table D.4.** Sample boundary cases

| **Test** | **Item** | **Input** | **Expected result** |
|---|---|---|---|
| UT-14 | PIN, stored PIN is 1234 | 1234; 4321; 123; 12345 | Accept; reject; reject; reject |
| UT-15 | Geofence radius in metres | 49; 50; 100; 500; 501 | Reject; accept; accept (default); accept; reject |
| UT-10 | Audio gap in seconds | 4.9; 5.0 | No flag; flag |
| UT-17 | Time to acknowledgement in seconds | None at 59; none at 60; acknowledged at 30 | No SMS; SMS; no SMS |
| BT-12 | Days of feedback | 13; 14 | Threshold unchanged; threshold adjusted |
| BT-11 | Clip length in seconds, and SNR in dB | 2.9 s; 3.0 s; 9 dB; 10 dB | Reject; accept; reject; accept |

Table D.5 gives a sample alert for FT-10, IT-05 and IT-07, and a sample heatmap record for UT-19. The position is a test value in Islamabad and not a real person’s position.

**Table D.5.** Sample alert and heatmap record

| **Record** | **Field** | **Sample value** |
|---|---|---|
| Alert | created_at | A test time in ISO 8601 format |
| Alert | latitude, longitude | 33.72, 73.04 |
| Alert | threat_score | 0.82 |
| Alert | audio clip | A 5-second test recording |
| Alert | snapshot | One test image, or none |
| SMS text | body | SheAlert: a contact may be in danger. Position: a map link with the coordinates. Please call now. |
| Heatmap point | latitude, longitude, | 33.72, 73.04, the time of the test alert. No other |
| recorded_at | field. | |
