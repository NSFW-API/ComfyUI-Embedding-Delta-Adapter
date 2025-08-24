from .nodes_embdelta import LoadEmbDeltaAdapter, ApplyEmbDeltaWANTextEmbeds, ApplyEmbDeltaConditioning, ProbeWANTextEmbeds, CompareWANTextEmbeds, InspectEmbDeltaCheckpoint

NODE_CLASS_MAPPINGS = {
    "LoadEmbDeltaAdapter": LoadEmbDeltaAdapter,
    "ApplyEmbDeltaWANTextEmbeds": ApplyEmbDeltaWANTextEmbeds,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LoadEmbDeltaAdapter": "Load EmbDelta Adapter",
    "ApplyEmbDeltaWANTextEmbeds": "Apply EmbDelta (WAN TextEmbeds)",
}
