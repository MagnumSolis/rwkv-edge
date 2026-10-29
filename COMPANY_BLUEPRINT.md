# RuaKuv: Company Blueprint v1

Compiled Oct 29, 2026 by Aditya Pradhan with Vibe. Working name RuaKuv ("RWKV" spoken aloud). This is the master company document: positioning, evidence, products, pricing, GTM, and plan. Supersedes the RuaKuvSDK deepfake-detector positioning.

## 1. The company in one sentence

**We are the audit layer for synthetic media.** Companies hand us the video and AI content touching their business, whichever way it flows: what comes in (evidence, claims, onboarding sessions) and what goes out (ads, testimonials, published content). We return evidence-grade verdicts: authentic, edited here, synthetic here, with frame ranges, named signals, confidence levels, and a report their regulator, insurer, or judge will accept.

What we are NOT: a deepfake detection API selling scores. Scores are a commodity at $0.02 per video. Evidence packets are a different product class.

## 2. Why now: the loss and regulatory numbers

| Driver | Number | Source class |
|---|---|---|
| Global deepfake / synthetic identity fraud losses | $25B+ annually | FinCEN / WEF tracking |
| AI-driven KYC fraud attempts | +245% YoY | Sumsub |
| Share of identity fraud using generative AI | 42% | Entrust / Gartner |
| Average enterprise loss per executive deepfake | $1.85M | Industry loss data |
| Largest single video-call deepfake heist | $25.6M | HK Police |
| Indian insurance fraud | Rs 45,000 to 60,000 Cr per year | Industry estimates |
| US: AI-generated reviews/testimonials | Banned, FTC rule in force Oct 2024 | FTC |
| EU: synthetic content labeling | AI Act Art. 50 in force Aug 2, 2026 | European Commission |
| India: ad labeling of synthetic content | ASCI guidelines, Sept 2026 | ASCI |
| India: electronic evidence certificates | Mandatory, BSA s.63 (formerly s.65B) | Bharatiya Sakshya Adhiniyam |
| Proof institutions pay for digital trust | Cyabra record revenue +39% YoY, $500k single deal (Q2 2026) | Public company filing |

The one-liner for why anyone pays: **an audit that costs tens of rupees is priced against losses that run into crores per incident, and against obligations that are now law.**

## 3. The moat: what we have actually done

Everything below is measured on real silicon, documented in the repo (docs 10, 13, 14), and independently replicated:

- Vision-RWKV-Tiny exported, graph-reformulated (23,007 to 2,288 ops), and deployed bare-metal on the OnePlus 15R Hexagon v81 NPU.
- Mixed INT16/INT8 quantization: cosine 0.9968 vs FP32 on-device (gate was 0.98), memory cut 85% (52.4 MB to 7.78 MB), latency improved 8x (521 to 64.5 ms).
- Independently re-verified on Qualcomm AI Hub: 4.76 ms on a hosted Hexagon v81 device, device cosine 0.999995.
- Research finding with report-grade evidence: naive INT8 quantization collapses recurrent-state models (0.283 / 0.063 cosine); precision allocation, not quantization avoidance, is the fix.
- Generator-agnostic signals: motion-physics consistency and rPPG physiology, validated by a 270-paper literature map with 30 full-text deep reads. No published work fuses these signals in a measured on-NPU deployment.
- Methodology DNA: pre-registered criteria, stop-at-every-gate protocol, documented retraction. That is audit culture, and it is the brand.

## 4. Product line A: inbound evidence audits

Four audit layers, each priced and sellable alone:

1. **Origin and integrity.** Synthetic/manipulation detection (our engine: physics violations, missing pulse, injection artifacts), edit-history timeline (cuts, splices, re-encode generations, speed changes), capture forensics (metadata, codec and GOP fingerprints, double compression, PRNU sensor patterns, screen-recording tells), provenance check (C2PA present, valid, or absent).
2. **Context.** Geolocation (landmarks, signage, satellite matching), chronolocation (shadow angles, weather cross-checks), audio forensics (transcription, dialect, background sounds), entity extraction (vehicles, plates, uniforms, documents, people counts, all claims as structured data).
3. **Corroboration.** Recycled-content detection (is this "new" clip old and mislabeled), first-appearance tracing, claim cross-checks against records.
4. **The audit packet.** Verdicts per layer, confidence per finding, methodology appendix, human analyst sign-off, chain of custody, BSA s.63-compliant certificate format for Indian courts.

Delivery tiers: async batch verification (launch: recorded sessions and claim videos), real-time session verification (second), on-device verification (the privacy moat: raw biometric video never leaves the phone, which DPDP makes a requirement rather than a feature).

Customer offerings:

| Customer | What they buy | Price point |
|---|---|---|
| Insurers (motor, health) | Per claim-video audits: real, unedited, from the claimed event and date | Rs 5 to 20 per video at volume; Rs 25 to 50L/yr enterprise tier |
| Courts and lawyers | BSA s.63 authentication packets for disputed video evidence | Per-case fees, tens of thousands to lakhs |
| Enterprises | Deepfake incident response: 48-hour verdict packet, takedown dossier, legal-ready evidence | Rs 5 to 10L annual retainer |
| KYC vendors | White-label per-session verification of onboarding recordings | Rs 8 to 10 per verified session |
| Newsrooms | Verification on demand | Pro-bono credibility work only, not a revenue line |

## 5. Product line B: outbound content-compliance audits

The mirror product: we audit a company's own AI-generated content before it goes to the internet.

- Pre-publication audit per campaign or content batch: labeling compliance per ASCI (India), EU AI Act Art. 50, and FTC rules; AI-generated testimonial and review compliance; hallucinated or misleading product claims; IP and persona rights in generated imagery; C2PA provenance stamping so compliance is provable later.
- Pipeline certification: annual renewal, "this brand's AI content process is audited-compliant."
- Buyers: brands, ad agencies, e-commerce marketplaces, influencer networks.
- Regulatory anchors verified with dates: FTC Reviews and Testimonials Rule (in force Oct 2024), EU AI Act Art. 50 transparency obligations (in force Aug 2, 2026), ASCI Guidelines for Responsible Labelling of Synthetically Generated Content in Advertising (Sept 2026), IAB AI Transparency and Disclosure Framework (Jan 2026, updated Aug 2026).

Sequencing decision: inbound first (demand is mandated today by courts and fraud losses), outbound second (announced when the first ASCI enforcement action makes every brand's legal team search for an auditor).

## 6. Pricing principles

- Price on evidence value, never scan count: Rs 50 to 500 per audit packet at volume, retainers at the top.
- Never approach the commodity floor ($0.02 per video class, Hive-style pricing) or compete with per-scan APIs on price.
- Reference points: Reality Defender-style platform minimums around $1,500+/month show enterprise willingness; Cyabra's $500k agreement shows the ceiling for institutional trust products.

## 7. Competition and the empty shelf

| Class | Players | What they prove | What they lack |
|---|---|---|---|
| Detection APIs | Hive, Sensity, Reality Defender | Enterprises pay per scan today | Scores, not evidence; no analyst layer, no legal formats |
| Narrative intelligence | Cyabra (public), Logically, Aletheia | Institutions pay six-figure deals for "what is real online" | Behavioral/social layers, not forensic media evidence |
| Traditional forensics | Kroll-class globally; Truth Labs, Sanmati, Cyber Privilege in India | Courts pay for video authentication today | Human-only, slow, fragmented, no AI engine |
| OSINT verification | Bellingcat (nonprofit), boutiques | The methodology is proven and trainable | Not a commercial product; no automation |

**The empty shelf:** nobody fuses an automated detection engine, analyst-layer context auditing, and legally formatted evidence packets, priced per artifact, for Indian insurance, legal, and enterprise buyers. APIs have tech but sell scores; labs sell outcomes but have no tech.

## 8. The pitch

One-liner: **"We verify that video is real. Companies send us the media touching their business and get back court-ready verdicts with evidence. We charge per audit. Our models run so efficiently they execute on a phone's own AI chip, which makes us the privacy-compliant option in India."**

What we do: audit layer for synthetic media, evidence packets with frame ranges, generator-agnostic signals.

What we have done (receipts): Vision-RWKV quantized and deployed on a real NPU with 99.7% accuracy retained, 85% memory cut, 8x latency gain, independently replicated on Qualcomm's platform at under 5 ms; a solved research problem (INT8 collapse) documented on-device; a 270-paper competitive map confirming no one has done this on-device.

What we will do: inbound audits for insurers, courts, and KYC vendors (revenue now), outbound compliance audits for brands (product line two, riding FTC/EU/ASCI obligations), real-time and on-device tiers as the moat deepens.

Objection handlers:

- "Aren't deepfake detectors saturated?" Cloud detection APIs are. They sell a score; we sell a defensible verdict with evidence, plus the on-device privacy option they architecturally cannot offer.
- "What if GPT-7 makes better fakes?" That is why we check physics and physiology, not artifacts. A perfect generator still has to fake a heartbeat and obey motion physics, which our literature map shows no one has solved.
- "You're students." We have receipts most funded startups lack: measured results on real silicon, independently replicated, with a published methodology. Ask for the report.

## 9. Go-to-market

1. Insurers (entry, mandated demand): 10 discovery conversations with motor and health claims/SIU heads; pilot: audit 500 historical claim videos, publish the catch-rate.
2. Courts and lawyers (entry): partner with 2 litigation firms on disputed-evidence cases; first BSA s.63 packet is the marketing artifact.
3. KYC vendors (scale): white-label per-session verification, no integration beyond forwarding recordings.
4. Enterprises (retainers): incident-response product launched with the first publicized deepfake incident we handle.
5. Outbound compliance (phase two): agencies and brands, timed to ASCI enforcement.
6. Do-not-sell: political fact-checking, consumer app, newsroom verification as a revenue line.

## 10. Guardrails (what kills an audit firm)

1. One confident wrong verdict. Publish false-positive rates per finding type; human sign-off on every packet; never stamp what we cannot evidence.
2. We audit media, not narratives. No political fact-checking, ever.
3. No text-AI detection (unreliable, litigated, fatal to trust).
4. Expand by shared buyer, not by modality; new media types only after published accuracy on the current one.
5. DPDP by design: data minimization, zero retention defaults, on-device tier as the compliance answer.

## 11. First 90 days

1. Publish the case study from the MLEE numbers (methodology and results, no code secrets).
2. Verdict engine v0: fuse shot-segmentation, physics signal, rPPG gate, backbone features; define the verdict-packet schema.
3. Eval harness: run the VidAudit six-control protocol on public benchmarks (DFDC, Deepfake-Eval-2024); publish the report. Nobody else passes it honestly; if we do not, we say so.
4. 20 customer conversations (10 insurers, 5 law firms, 5 agencies); convert 3 paid pilot audits.
5. SISFS and PIEDS applications (non-dilutive runway).
6. Team: Lakshit owns engine and cloud pipeline (his AI Hub track is the exact skill set); hire analyst #1 (OSINT-trained) by month 4; Aditya owns product, sales, and audits.

## 12. Funding path

Non-dilutive first: SISFS (Rs 20L grant, student-team eligible) + PIEDS incubation, plus pilot revenue. Pre-seed Rs 2 to 4 Cr at month 9 to 18, raised on wedge revenue plus the published eval report. Seed math to validate: Rs 13 to 16 Cr ARR (the $1.5 to 2M seed bar) equals roughly 110 to 130k verified sessions per month at Rs 8 to 10 average, blended with court per-case fees and enterprise retainers. Fundraise comp: Cyabra (institutions pay for digital trust, and it compounds).

## Sources

- FinCEN / WEF / Sumsub / Entrust loss statistics as compiled in AI Deepfake Fraud Statistics 2026 (voxbooster.com/blog/ai-deepfake-fraud-statistics-2026/)
- Insurance Fraud in India: Six Patterns and Controls (venturesathi.com/industry-blogs/bfsi/insurance-fraud-india/)
- Cyabra Q2 2026 results (ir.cyabra.com/news-events/press-releases/detail/48/cyabra-delivers-record-second-quarter-revenue-with-39-year-over-year-growth)
- FTC Consumer Reviews and Testimonials Rule (ftc.gov/business-guidance/resources/consumer-reviews-testimonials-rule-questions-answers)
- EU AI Act transparency quick facts (digital-strategy.ec.europa.eu/en/factpages/quick-facts-transparency-rules-ai-systems)
- ASCI synthetic content labelling guidelines press release (ascionline.in)
- IAB AI Transparency and Disclosure Framework (iab.com)
- BSA s.63 / Section 65B certificate guide (shoneekapoor.com/articles/section-65b-section-63-bsa-certificate-pdf)
- Internal: repo docs 10/13/14 (measured results), docs 17 to 21 (AI Hub track, literature map), MLEE report
