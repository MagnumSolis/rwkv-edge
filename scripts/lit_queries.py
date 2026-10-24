"""Search queries for the literature map (abstract-level). id -> (group, query, use_category_filter)."""
CAT = "(cat:cs.CV OR cat:cs.LG OR cat:eess.IV OR cat:cs.CR OR cat:cs.MM)"
DATE = "submittedDate:[201901010000 TO 202610242359]"

Q = [
 # A. AI-generated / text-to-video detection
 (1, "A", 'abs:"AI-generated video" AND (abs:detection OR ti:detect*)'),
 (2, "A", 'abs:"text-to-video" AND abs:detect*'),
 (3, "A", 'abs:(Sora OR "video diffusion") AND abs:(detect* OR forensic*)'),
 (4, "A", 'ti:"generated video" AND abs:benchmark AND abs:detect*'),
 (5, "A", 'abs:"diffusion-generated" AND abs:(video OR temporal) AND abs:detect*'),
 (6, "A", 'abs:(GenVideo OR GenBuster OR DeMamba OR VidProM)'),
 # B. face-swap / reenactment, cross-dataset
 (7, "B", 'ti:deepfake AND ti:detect* AND abs:"cross-dataset"'),
 (8, "B", 'abs:deepfake AND abs:(generaliz* OR unseen) AND abs:(FaceForensics OR "Celeb-DF" OR DFDC OR DeeperForensics)'),
 (9, "B", 'abs:("face-swap" OR "face swap" OR reenactment) AND abs:detect*'),
 (10, "B", 'ti:"face forgery" AND abs:(generaliz* OR "cross-domain")'),
 (11, "B", 'abs:deepfake AND abs:(benchmark OR survey)'),
 (12, "B", 'abs:"FaceForensics++" AND abs:(transformer OR "vision transformer")'),
 # C. temporal / motion / physics
 (13, "C", 'abs:deepfake AND abs:("temporal inconsistency" OR "temporal consistency")'),
 (14, "C", 'abs:(deepfake OR forgery) AND abs:("optical flow" OR motion)'),
 (15, "C", 'abs:("fake video" OR deepfake) AND abs:(physics OR physical OR lighting OR geometry OR "3D consistency")'),
 (16, "C", 'abs:(deepfake OR "generated video") AND abs:(trajectory OR "feature dynamics" OR "frame-to-frame")'),
 (17, "C", 'abs:(lip OR "lip-sync" OR audio-visual) AND abs:deepfake AND abs:detect*'),
 (18, "C", 'abs:"video forensics" AND abs:(temporal OR motion)'),
 # D. rPPG / biological signal
 (19, "D", 'abs:(rPPG OR "remote photoplethysmography") AND abs:(deepfake OR "fake video")'),
 (20, "D", 'abs:(photoplethysmography OR "heart rate" OR "blood volume") AND abs:(deepfake OR forgery)'),
 (21, "D", 'abs:(physiological OR "biological signal" OR biometric) AND abs:deepfake AND abs:detect*'),
 (22, "D", 'abs:(DeepFakesON-Phys OR FakeCatcher OR PPG) AND abs:detect*'),
 (23, "D", 'abs:(rPPG OR "remote photoplethysmography") AND abs:(transformer OR foundation OR benchmark)'),
 (45, "D", 'abs:(rPPG OR photoplethysmograph*) AND abs:(deepfake OR fake OR forgery OR synthetic OR generated)'),  # added after Q19 returned only 8 hits
 # E. RWKV / linear attention / SSM vision
 (24, "E", 'abs:(RWKV OR "Vision-RWKV" OR "Restore-RWKV" OR "Diffusion-RWKV")'),
 (25, "E", 'abs:(Mamba OR "state space model") AND abs:(vision OR image OR video) AND abs:(detect* OR classification)'),
 (26, "E", 'abs:"linear attention" AND abs:(vision OR image) AND abs:(efficient OR edge)'),
 (27, "E", 'abs:(Mamba OR RWKV OR "state space") AND abs:(deepfake OR forgery OR "AI-generated")'),
 (28, "E", 'ti:(VMamba OR "Vision Mamba" OR Vim OR VideoMamba)'),
 (29, "E", 'abs:(xLSTM OR RetNet OR "linear transformer") AND abs:vision'),
 # F. quantization / on-device
 (30, "F", 'abs:quantiz* AND abs:("vision transformer" OR ViT) AND abs:(post-training OR PTQ)'),
 (31, "F", 'abs:(quantiz* OR low-bit) AND abs:(Mamba OR RWKV OR "state space" OR "linear attention")'),
 (32, "F", 'abs:(NPU OR Hexagon OR Qualcomm OR mobile OR smartphone) AND abs:(transformer OR vision) AND abs:(latency OR deploy*)'),
 (33, "F", 'abs:(deepfake OR forgery) AND abs:(lightweight OR mobile OR edge OR on-device OR real-time)'),
 (34, "F", 'abs:(w8a16 OR "16-bit activation" OR "mixed precision") AND abs:quantiz* AND abs:vision'),
 (35, "F", 'abs:outlier AND abs:quantiz* AND abs:(transformer OR "language model") AND abs:activation'),
 # G. flow matching / FlowAR / HOFAR
 (36, "G", 'abs:(FlowAR OR HOFAR OR "high-order flow" OR "flow autoregressive")'),
 (37, "G", 'abs:"flow matching" AND abs:(image OR video) AND abs:(generat* OR autoregressive)'),
 (38, "G", 'abs:("flow matching" OR "rectified flow") AND abs:(detect* OR forensic* OR fake)'),
 (39, "G", 'abs:"visual autoregressive" AND abs:(detect* OR "scale-wise" OR "next-scale")'),
 # H. AI-generated image detection
 (40, "H", 'abs:("AI-generated image" OR "synthetic image" OR "generated image") AND abs:detect*'),
 (41, "H", 'abs:(universal OR generalizable) AND abs:("fake image" OR "synthetic image" OR "GAN-generated" OR diffusion) AND abs:detect*'),
 (42, "H", 'abs:(frequency OR spectral OR spectrum) AND abs:(GAN OR diffusion) AND abs:(artifact* OR detect*)'),
 (43, "H", 'abs:CLIP AND abs:(fake OR "AI-generated" OR synthetic) AND abs:detect*'),
 (44, "H", 'abs:diffusion AND abs:("image detection" OR "detecting diffusion" OR DIRE OR "reconstruction error") AND abs:(fake OR generated)'),
]
CAT_GROUPS = set("ABCDH")

def full_query(qid):
    for i, g, q in Q:
        if i == qid:
            parts = [f"({q})", DATE]
            if g in CAT_GROUPS:
                parts.insert(1, CAT)
            return " AND ".join(parts)
    raise KeyError(qid)
