"""Live placement checks must survive the hot-hook optimization."""
import pytest


def test_recording_does_not_create_forward_evidence_or_hide_wrong_devices():
    torch = pytest.importorskip("torch")
    from ocr_runtime.torch_placement import TorchPlacementAudit
    model = torch.nn.Linear(2, 2)
    audit = TorchPlacementAudit("cpu")
    audit.attach(model, "decoder")
    audit.recording_graph = True
    model(torch.ones(1, 2))
    assert not audit.counts
    with pytest.raises(RuntimeError, match="no observed"):
        audit.report(require_inference=True)
    audit.recording_graph = False
    model(torch.ones(1, 2))
    assert audit.counts == {"decoder": 1}
    audit.recording_graph = True
    model.to("meta")(torch.empty(1, 2, device="meta"))
    with pytest.raises(RuntimeError, match="wrong Torch placement"):
        audit.report()


def test_nested_inputs_outputs_and_live_parameters():
    torch = pytest.importorskip("torch")
    from ocr_runtime.torch_placement import TorchPlacementAudit
    class Nested(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))
        def forward(self, value):
            return {"readings": [value, (value,)]}
    model = Nested()
    audit = TorchPlacementAudit("cpu")
    audit.attach(model, "recognizer")
    model(torch.ones(2))
    assert audit.report(require_inference=True)["forward_calls"] == {"recognizer": 1}
    model.weight = torch.nn.Parameter(torch.ones(1, device="meta"))
    model(torch.ones(2))
    with pytest.raises(RuntimeError, match="wrong Torch placement"):
        audit.report(require_inference=True)
    for handle in audit.handles: handle.remove()


def test_custom_parameter_iterator_still_checked():
    torch = pytest.importorskip("torch")
    from ocr_runtime.torch_placement import TorchPlacementAudit
    class Custom(torch.nn.Module):
        def parameters(self, recurse=True):
            return iter([torch.ones(1, device="meta")])
        def forward(self, value):
            return value
    audit = TorchPlacementAudit("cpu")
    model = Custom()
    audit.attach(model, "custom")
    model(torch.ones(1))
    with pytest.raises(RuntimeError, match="wrong Torch placement"):
        audit.report()
    for handle in audit.handles: handle.remove()


def test_null_parameters_do_not_create_inference_evidence():
    torch = pytest.importorskip("torch")
    from ocr_runtime.torch_placement import TorchPlacementAudit
    model = torch.nn.Identity()
    model.register_parameter("unused", None)
    audit = TorchPlacementAudit("cpu")
    audit.attach(model, "blank")
    model(torch.ones(1))
    assert audit.report()["not_exercised"] == ["blank"]
    with pytest.raises(RuntimeError, match="no observed"):
        audit.report(require_inference=True)
    for handle in audit.handles: handle.remove()
