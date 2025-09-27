import numpy as np
from insightface.app import FaceAnalysis

# Load ArcFace model (buffalo_l)
app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
app.prepare(ctx_id=0)
