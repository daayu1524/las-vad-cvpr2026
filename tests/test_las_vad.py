"""Comprehensive unit and smoke test suite for CVPR 2026 LAS-VAD."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import torch

from las_vad.configs.presets import LASVADConfig, load_anomaly_attributes
from las_vad.data.datasets import (
    DatasetBundle,
    GTInterval,
    TestVideoItem,
    parse_ucf_label_vec,
    parse_xd_label_vec,
    process_feat_with_mask,
    split_feat_for_inference,
)
from las_vad.engine.losses import LASVADLoss
from las_vad.engine.metrics import (
    Proposal,
    compute_coarse_metrics,
    compute_detection_map,
    expand_snippet_scores,
    generate_fine_proposals,
)
from las_vad.engine.trainer import seed_everything, train_and_evaluate
from las_vad.models.acc_module import ACCModule, dfs_connected_components
from las_vad.models.las_vad import LASVAD


@pytest.mark.parametrize("d_in,num_classes", [(512, 7), (1024, 7), (2048, 14)])
def test_forward_backward_finite_gradients(d_in: int, num_classes: int) -> None:
    """Test 1: Forward & backward pass with finite gradients for CLIP(512) & I3D(1024/2048)."""
    seed_everything(42)
    cfg = LASVADConfig(
        d_in=d_in,
        d_model=512,
        num_classes=num_classes,
        max_len=32,
        window_size=8,
        use_aat=True,
        use_acc=True,
        use_iam=True,
    )
    x_lang = torch.randn(num_classes, 512)
    x_aux = torch.randn(num_classes, 512)
    model = LASVAD(cfg, x_lang=x_lang, x_aux=x_aux)
    criterion = LASVADLoss(cfg)

    bsz, seq_len = 4, 24
    x = torch.randn(bsz, seq_len, d_in)
    lengths = torch.tensor([24, 18, 12, 9], dtype=torch.long)
    label_vec = torch.zeros(bsz, num_classes)
    label_vec[0, 0] = 1.0  # normal
    label_vec[1, 0] = 1.0  # normal
    label_vec[2, 1] = 1.0  # abnormal single-label
    label_vec[3, 1] = 1.0  # abnormal multi-label
    label_vec[3, 2] = 1.0

    model.train()
    out = model(x, lengths=lengths, label_vec=label_vec)
    losses = criterion(out, label_vec=label_vec, lengths=lengths)
    losses["loss_total"].backward()

    assert torch.isfinite(losses["loss_total"]).item()
    assert float(losses["loss_cst"].item()) >= 0.0
    grad_params = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert len(grad_params) > 0
    for p in grad_params:
        assert torch.isfinite(p.grad).all().item()


def test_valid_length_padding_isolation() -> None:
    """Test 2: Exact padding isolation: max |valid_output(padded) - valid_output(unpadded)| < 1e-6."""
    seed_everything(7)
    cfg = LASVADConfig(
        d_in=512,
        d_model=512,
        num_classes=7,
        max_len=64,
        window_size=8,
        dropout=0.0,
        use_aat=True,
        use_acc=True,
        use_iam=True,
    )
    model = LASVAD(cfg, x_lang=torch.randn(7, 512), x_aux=torch.randn(7, 512))
    model.eval()

    t_valid = 19
    t_padded = 48
    x_unpad = torch.randn(1, t_valid, 512)
    x_pad = torch.randn(1, t_padded, 512) * 100.0  # garbage in padded tail
    x_pad[:, :t_valid, :] = x_unpad

    with torch.no_grad():
        out_unpad = model(x_unpad, lengths=torch.tensor([t_valid]))
        out_pad = model(x_pad, lengths=torch.tensor([t_valid]))

    for key in ("x_h", "x_f", "x_int", "q_b1", "q_m", "q_l", "q_a", "p_f", "coarse_fused"):
        a = out_unpad[key][:, :t_valid]
        b = out_pad[key][:, :t_valid]
        max_diff = float((a - b).abs().max().item())
        assert max_diff < 1e-6, f"Padding leakage detected in {key}: max_diff={max_diff}"
        # Verify padded positions are strictly zeroed
        tail_max = float(out_pad[key][:, t_valid:].abs().max().item())
        assert tail_max == 0.0, f"Non-zero padded tail in {key}: {tail_max}"


def test_iam_prototype_ema_and_nonnegative_contrastive_loss() -> None:
    """Test 3: IAM prototypes update via EMA in train(), stay frozen in eval(), L_cst >= 0."""
    seed_everything(123)
    cfg = LASVADConfig(d_in=512, d_model=512, num_classes=7, max_len=32, use_iam=True, use_acc=False)
    model = LASVAD(cfg, x_lang=torch.randn(7, 512), x_aux=torch.randn(7, 512))
    assert model.iam is not None

    proto_before = model.iam.prototypes.clone()
    x = torch.randn(4, 20, 512)
    lengths = torch.tensor([20, 16, 15, 18])
    y = torch.zeros(4, 7)
    y[0, 0] = 1.0
    y[1, 0] = 1.0
    y[2, 1] = 1.0
    y[3, 2] = 1.0

    # Train mode: prototypes must update and L_cst >= 0
    model.train()
    out_tr = model(x, lengths=lengths, label_vec=y)
    proto_after_train = model.iam.prototypes.clone()
    assert not torch.allclose(proto_before, proto_after_train), "IAM prototypes did not update during train()"
    assert float(out_tr["loss_cst"].item()) >= 0.0

    # Eval mode: prototypes must remain strictly frozen
    model.eval()
    with torch.no_grad():
        out_ev = model(x, lengths=lengths, label_vec=y)
    proto_after_eval = model.iam.prototypes.clone()
    assert torch.equal(proto_after_train, proto_after_eval), "IAM prototypes mutated during eval()"
    assert float(out_ev["loss_cst"].item()) == 0.0


def test_acc_dfs_kmeans_and_label_prior_masking() -> None:
    """Test 4: ACC DFS partitioning, K-Means(k=r) option, and training video-label prior masking."""
    # Exact DFS component check on a 5-node graph with 2 disconnected components {0,1,2} and {3,4}
    adj = np.zeros((5, 5), dtype=bool)
    for u, v in [(0, 1), (1, 2), (3, 4)]:
        adj[u, v] = adj[v, u] = True
    np.fill_diagonal(adj, True)
    comps = dfs_connected_components(adj)
    assert comps == [[0, 1, 2], [3, 4]]

    # Construct 2 videos: video 0 is normal, video 1 has anomaly class 2 only (out of 7 classes)
    bsz, seq_len, num_classes = 2, 12, 7
    x_f = torch.zeros(bsz, seq_len, 16)
    # Two distinct feature clusters per video
    x_f[:, :6, :8] = 1.0
    x_f[:, 6:, 8:] = 1.0
    q_l = torch.softmax(torch.randn(bsz, seq_len, num_classes), dim=-1)
    p_f = torch.softmax(torch.randn(bsz, seq_len, num_classes), dim=-1)
    valid_mask = torch.ones(bsz, seq_len, dtype=torch.bool)
    valid_mask[1, 10:] = False

    label_vec = torch.zeros(bsz, num_classes)
    label_vec[0, 0] = 1.0  # normal video
    label_vec[1, 2] = 1.0  # abnormal video with class 2 ONLY

    acc_dfs = ACCModule(eta=0.5, tau=0.9, mode="dfs", use_rectify=True, use_label_prior=True)
    pseudo_dfs, n_comps_dfs = acc_dfs(x_f, q_l, p_f, valid_mask, label_vec=label_vec)
    assert n_comps_dfs == [2, 2]
    assert not pseudo_dfs.requires_grad

    # Video 0 (normal): all valid frames forced to normal class 0
    assert torch.allclose(pseudo_dfs[0, :, 0], torch.ones(seq_len))
    assert torch.allclose(pseudo_dfs[0, :, 1:], torch.zeros(seq_len, num_classes - 1))

    # Video 1 (abnormal class 2): classes {1, 3, 4, 5, 6} must be strictly 0; padded tail 0
    for forbidden in (1, 3, 4, 5, 6):
        assert float(pseudo_dfs[1, :10, forbidden].abs().max().item()) == 0.0
    assert torch.allclose(pseudo_dfs[1, :10, :].sum(dim=-1), torch.ones(10), atol=1e-5)
    assert float(pseudo_dfs[1, 10:, :].abs().max().item()) == 0.0

    # K-Means(k=r) alternative
    acc_km = ACCModule(eta=0.5, tau=0.9, mode="kmeans", use_rectify=True, use_label_prior=True)
    pseudo_km, n_comps_km = acc_km(x_f, q_l, p_f, valid_mask, label_vec=label_vec)
    assert n_comps_km == [2, 2]
    assert torch.allclose(pseudo_km[0, :, 0], torch.ones(seq_len))


def test_autoloc_oic_nms_and_map_exactness() -> None:
    """Test 5: AutoLoc OIC + NMS + mAP@IoU (0.1..0.5, AVG) exactness on synthetic intervals."""
    # Video with 40 snippets (640 frames), class 1 active on snippets [10, 20) -> frames [160, 320)
    p_f = np.zeros((40, 4), dtype=np.float32)
    p_f[:, 0] = 0.95
    p_f[10:20, 0] = 0.05
    p_f[10:20, 1] = 0.90

    props = generate_fine_proposals(
        video_id="vid_1",
        p_f=p_f,
        num_frames=640,
        theta_v=0.1,
        theta_s=0.2,
        oic_alpha=0.25,
        nms_iou=0.5,
        snippet_len=16,
    )
    assert len(props) == 1
    assert props[0].class_idx == 1
    assert props[0].start_frame == 160 and props[0].end_frame == 320
    assert props[0].score > 0.8

    gts = [GTInterval(video_id="vid_1", class_idx=1, start_frame=160, end_frame=320)]
    res_perfect = compute_detection_map(props, gts, num_anomaly_classes=3)
    assert res_perfect["AVG"] == pytest.approx(100.0, abs=1e-6)
    for k in ("0.1", "0.2", "0.3", "0.4", "0.5"):
        assert res_perfect["mAP@IoU"][k] == pytest.approx(100.0, abs=1e-6)

    # Shifted proposal: [240, 400) vs GT [160, 320) -> inter=80, union=240, IoU=1/3=0.3333
    # Should match at 0.1, 0.2, 0.3 (100%) and miss at 0.4, 0.5 (0%) -> AVG = 60.0%
    shifted = [Proposal(video_id="vid_1", class_idx=1, start_frame=240, end_frame=400, score=0.9)]
    res_shifted = compute_detection_map(shifted, gts, num_anomaly_classes=3)
    assert res_shifted["mAP@IoU"]["0.3"] == pytest.approx(100.0, abs=1e-6)
    assert res_shifted["mAP@IoU"]["0.4"] == pytest.approx(0.0, abs=1e-6)
    assert res_shifted["AVG"] == pytest.approx(60.0, abs=1e-6)


def test_parsers_attributes_and_end_to_end_cpu_smoke(tmp_path: Path) -> None:
    """Test 6: Attribute JSON, label parsers, and 2-batch end-to-end CPU train + eval smoke test."""
    for ds, n_cls in [("ucf", 14), ("xd", 7)]:
        for style in ("default_gpt4_style", "alt_llm_deepseek_style"):
            cats, attrs = load_anomaly_attributes(ds, style=style)
            assert len(cats) == n_cls and len(attrs) == n_cls
            assert all(len(a.strip()) > 10 for a in attrs)

    assert parse_xd_label_vec("Movie__#00_label_A").tolist() == [1, 0, 0, 0, 0, 0, 0]
    assert parse_xd_label_vec("Movie__#00_label_B1-G-0").tolist() == [0, 1, 0, 0, 0, 0, 1]
    assert parse_ucf_label_vec("Explosion012_x264")[6] == 1.0
    assert parse_ucf_label_vec("Normal_Videos001_x264")[0] == 1.0

    # Test feature padding/splitting helpers
    pf, pl = process_feat_with_mask(np.ones((15, 512), dtype=np.float32), max_len=32)
    assert pf.shape == (32, 512) and pl == 15 and pf[15:].sum() == 0.0
    sp, sp_l, orig_t = split_feat_for_inference(np.ones((40, 512), dtype=np.float32), max_len=16)
    assert sp.shape == (3, 16, 512) and sp_l.tolist() == [16, 16, 8] and orig_t == 40

    # Build tiny synthetic dataset bundle (2 batches of 2 normal + 2 abnormal = 4 per batch)
    seed_everything(0)
    max_len = 24
    nor_x = np.random.randn(4, max_len, 512).astype(np.float32) * 0.2
    nor_l = np.array([20, 18, 24, 16], dtype=np.int64)
    nor_y = np.zeros((4, 7), dtype=np.float32)
    nor_y[:, 0] = 1.0

    abn_x = np.random.randn(4, max_len, 512).astype(np.float32) * 0.2 + 0.5
    abn_l = np.array([22, 19, 24, 17], dtype=np.int64)
    abn_y = np.zeros((4, 7), dtype=np.float32)
    abn_y[0, 1] = 1.0
    abn_y[1, 2] = 1.0
    abn_y[2, 6] = 1.0
    abn_y[3, 1] = 1.0
    abn_y[3, 6] = 1.0

    test_items = [
        TestVideoItem(
            video_id="nor_0",
            features=np.random.randn(1, 20, 512).astype(np.float32) * 0.2,
            num_snippets=20,
            num_frames=320,
            frame_gt=np.zeros(320, dtype=np.int8),
            label_vec=np.array([1, 0, 0, 0, 0, 0, 0], dtype=np.float32),
            gt_intervals=[],
        ),
        TestVideoItem(
            video_id="abn_0",
            features=np.random.randn(1, 20, 512).astype(np.float32) * 0.2 + 0.5,
            num_snippets=20,
            num_frames=320,
            frame_gt=np.concatenate([np.zeros(80, dtype=np.int8), np.ones(160, dtype=np.int8), np.zeros(80, dtype=np.int8)]),
            label_vec=np.array([0, 1, 0, 0, 0, 0, 0], dtype=np.float32),
            gt_intervals=[GTInterval("abn_0", 1, 80, 240)],
        ),
    ]

    bundle = DatasetBundle(
        name="xd",
        backbone="clip",
        num_classes=7,
        d_in=512,
        nor_x=nor_x,
        nor_l=nor_l,
        nor_y=nor_y,
        abn_x=abn_x,
        abn_l=abn_l,
        abn_y=abn_y,
        test_items=test_items,
    )
    cfg = LASVADConfig(
        dataset="xd",
        backbone="clip",
        d_in=512,
        d_model=512,
        num_classes=7,
        max_len=max_len,
        batch_half=2,
        epochs=1,
        lr=1e-3,
    )

    summary = train_and_evaluate(
        cfg=cfg,
        bundle=bundle,
        x_lang=torch.randn(7, 512),
        x_aux=torch.randn(7, 512),
        out_dir=tmp_path,
        run_name="smoke_xd",
        device=torch.device("cpu"),
        save_checkpoint=True,
        save_qualitative_ids=["abn_0"],
    )
    assert (tmp_path / "smoke_xd_summary.json").is_file()
    assert (tmp_path / "smoke_xd_qualitative.json").is_file()
    assert (tmp_path / "smoke_xd_best.pt").is_file()
    assert np.isfinite(summary["best_metrics"]["coarse"]["ap"])
    assert np.isfinite(summary["best_metrics"]["coarse"]["roc_auc"])
    assert np.isfinite(summary["best_metrics"]["fine"]["AVG"])

    # Verify coarse metrics helper directly
    expanded = expand_snippet_scores(np.array([0.1, 0.9]), target_frames=32, snippet_len=16)
    cm = compute_coarse_metrics(expanded, np.array([0] * 16 + [1] * 16), return_curves=True)
    assert cm["roc_auc"] == pytest.approx(100.0)
    assert cm["ap"] == pytest.approx(100.0)
