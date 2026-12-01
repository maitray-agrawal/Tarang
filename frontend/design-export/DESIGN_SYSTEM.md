# TARANG (तरंग) — AstraX Design System

## Brand & Tone
- Product: TARANG (तरंग) under AstraX brand
- Tagline: "When Sensors Fail, Intelligence Continues"
- Aesthetic: Clean minimal white industrial monitoring (1440px desktop-first), high-contrast operational readability, zero slanted cards, zero decorative gradients.

## Color Tokens
- Sidebar / Midnight: `#0B2A33`
- Primary Teal: `#0E7C7B`
- Positive Mint Surface: `#D7F2EA`
- Warning Amber: `#F5921E`
- Danger Red: `#D64545`
- Page Background: `#F6F7F8`
- Card Surface: `#FFFFFF` (1px solid `#E6E9EC` border, 12px border-radius)
- Text Primary: `#0F1B22`
- Text Muted: `#5B6B75`

## Modality Colors
- Vibration: `#0E7C7B` (Teal)
- Acoustic: `#F5921E` (Amber)
- Current: `#1F6FEB` (Blue)
- MTConnect (Context stream, not a physical sensor): `#7A8791` (Grey dashed)

## Typography
- UI / Headlines / Body: `Inter`
- Numerical Readouts, KPIs, Percentages, Timestamps: `JetBrains Mono`

## Navigation & Layout
- Left fixed sidebar (`#0B2A33`, ~240px): AstraX + TARANG (तरंग) logo mark, 4 routes (`Command Center`, `Signals & Fusion`, `Failure Lab`, `Research Bench`).
- Top header bar: Machine selector (`CNC MILL / VM20i`), `Replay` status badge (never "Live"), Time-range selector, Notification bell, User avatar.

## Honesty & Semantic Rules
1. Always label the stream `Replay` (never "Live Monitoring").
2. Keep Confidence (calibrated max class probability %) and Ensemble Uncertainty (0.00–1.00 normalized entropy with info tooltip) visually separate; never imply they sum to 100%.
3. Label MTConnect explicitly as contextual information (`Context`), not a physical sensor.
4. Distinguish `Observed` (teal check) vs `Inferred` (amber diamond + Ghost Channel chip).
5. Four required visual states: Normal, One Modality Failed (amber warning + Ghost Channel "Inferred"), Abstained ("Insufficient evidence" striped neutral), Recovering (teal outline + progress).
