# SheAlert Documentation Portal

Welcome to the central documentation hub for **SheAlert: An Automatic Women Safety System Using Sensors, Audio, and Camera**.

This documentation is maintained side-by-side with the codebase so that all team members, academic supervisors, and evaluation panels can understand the system architecture, mathematical formulations, engineering decisions, and current progress without having to decipher thousands of lines of raw code.

---

## 📚 Document Index

| Document | Purpose | Target Audience |
|---|---|---|
| [Current Model Status](CURRENT_MODEL_STATUS.md) | Canonical current ridge/frozen-YAMNet metrics, artifacts, matched-FAR results, and historical rejection notes. | All Team Members, Supervisors, Panel |
| [System Architecture Overview](file:///f:/SheAlert-Women-Safety-System/docs/ARCHITECTURE_OVERVIEW.md) | High-level system design, multi-modal pipeline, functional requirements (FR), and module boundaries. | All Team Members, Supervisors, Panel |
| [Stage 1 Technical Validation Audit](file:///f:/SheAlert-Women-Safety-System/docs/STAGE_1_VALIDATION_AUDIT.md) | Comprehensive scientific audit, matched-FAR comparison, UrduSER speaker analysis, and Step 1B resolution. | Supervisors, External Examiners, Panel |
| [Fusion, Phone Audio & Android App Status](FUSION_AND_PHONE_RESULTS.md) | Simulated fusion study (audio vs motion vs tiered), phone audio design, and what the Android app does and what was tested (emulator only). | All Team Members, Panel |
| [Android App](../shealert_android/README.md) | Build, emulator setup, install and use of the native Kotlin app. | Team, Panel demo |
| [Android Integration & Mobile Deployment Guide](file:///f:/SheAlert-Women-Safety-System/docs/ANDROID_INTEGRATION_GUIDE.md) | Complete Kotlin integration guide, 3-tier cascade, late fusion, and TFLite execution. | Mobile Leads (Hunain, Mahad) |
| [Stage 2 Field Audio Collection Protocol](file:///f:/SheAlert-Women-Safety-System/docs/STAGE2_FIELD_COLLECTION_PROTOCOL.md) | Standardized ethics, volunteer recording scripts, 6 acoustic environments, and Cohen's Kappa scoring. | Team Data Collection Leads |
| [FYP Panel Defense & Presentation Cheatsheet](file:///f:/SheAlert-Women-Safety-System/docs/PANEL_PRESENTATION_CHEATSHEET.md) | Quick-reference facts, verified metrics, architectural rationales, and bullet-proof answers to anticipated panel questions. | Defense Panel, Team Presenters |
| [FYP Viva Defense Slide Deck Outline](file:///f:/SheAlert-Women-Safety-System/docs/FYP_VIVA_DEFENSE_SLIDES_OUTLINE.md) | 15-slide defense presentation script with trauma literature defense, architecture, and verified metrics. | Defense Panel, Supervisors |
| [Module 3 & 4 Audio Pipeline Specification](file:///f:/SheAlert-Women-Safety-System/docs/MODULE_3_AUDIO_PIPELINE.md) | In-depth engineering documentation of the audio consolidation, quality control (QC), clipping rescue, and 5-fold stratification. | Moaz (Author), Team, ML Reviewers |
| [Collaboration & Side-by-Side Workflow](file:///f:/SheAlert-Women-Safety-System/docs/CONTRIBUTING_AND_WORKFLOW.md) | Git conventions, branch management, coding standards, and the protocol for keeping docs synchronized with code. | Team (Moaz, Mahad, Hunain) |
| [Engineering Work Log & Changelog](file:///f:/SheAlert-Women-Safety-System/docs/WORK_LOG.md) | Chronological log of development milestones, algorithmic decisions, and completed tasks. | Team, Supervisors |
| [Proposal Context & Requirements Spec](file:///f:/SheAlert-Women-Safety-System/SHEALERT_CONTEXT.md) | Verbatim functional specification and requirement IDs (FR-1.0 to LM-5) from the FYP proposal v2.1. | Reference |

---

## 👥 Team & Module Responsibilities

SheAlert is developed by BS Artificial Intelligence students at Air University, Islamabad (Department of Creative Technologies):

* **Mahad Jokhio (231242)**: Motion & Sensor AI (*Module 1: Sensor Collection & Normalization, Module 2: Multiclass LSTM*).
* **Moaz Hassan Khan Manj (231168)**: Audio Pipeline & Fusion Engine (*Module 3: Pre-processing & Cascaded VAD, Module 4: Urdu Distress Audio Pipeline, Module 5: Context-Adaptive Late Fusion*).
* **Hunain Ahmed (231156)**: Confirmation UI, SOS Pipeline & App (*Module 6: Confirmation Window, Module 7: Camera Fail-Safe, Module 8: Alert Dispatch, Module 9: Flutter App & Validation*).

**Supervisory Team:**
* **Dr. Samana Batool** (Supervisor, Assistant Professor)
* **Dr. Madiha Yousaf** (Co-Supervisor, Assistant Professor)
* **Ms. Maryam Aamir Ashraf** (Industrial Supervisor, Associate Data Scientist)

---

## 🚀 Quick Verification

To verify that the current audio pipeline passes all automated unit, integration, and simulation tests:

```bash
cd shealert_audio_pipeline
pytest -v
```

All 82 SheAlert project tests should pass cleanly (100% pass rate). Root pytest discovery is restricted to `shealert_audio_pipeline/tests/`.
