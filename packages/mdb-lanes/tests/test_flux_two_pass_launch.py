"""Finite launcher and authenticated collection mechanics; no scheduler calls."""
from __future__ import annotations

import hashlib
import json
import runpy
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

HERE = Path(__file__).resolve().parents[1] / "qualification"
L = runpy.run_path(str(HERE / "submit_flux_two_pass.py"))
C = runpy.run_path(str(HERE / "collect_flux_two_pass.py"))


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def test_storage_includes_remaining_step_and_new_project_joint_banks():
    config = {"transport_limits": {"max_expanded_bytes": 14 << 30, "max_member_bytes": 1536 << 20},
        "transaction_max_bytes": 1536 << 20}
    result = L["storage_plan"](config)
    assert result["single_parameter_bytes_lower_bound"] == 4907340800
    assert 335 << 20 < result["project_parameter_bytes_lower_bound"] < 336 << 20
    assert result["joint_parameter_banks"] == 5
    assert 468 << 20 < result["one_joint_parameter_bank_bytes_lower_bound"] < 469 << 20
    assert result["joint_parameter_bytes_lower_bound"] == 5 * result["one_joint_parameter_bank_bytes_lower_bound"]
    assert result["members"]["fused_weight"]["bytes"] == 169869440
    assert result["complete_output_bytes_lower_bound"] == 981473792
    for key, bound in (("max_member_bytes", 128 << 20), ("max_expanded_bytes", 4 << 30)):
        config["transport_limits"][key] = bound
        with pytest.raises(ValueError, match="custody bounds"):
            L["storage_plan"](config)
        config["transport_limits"] = {"max_expanded_bytes": 14 << 30, "max_member_bytes": 1536 << 20}


def test_sealed_command_offline_native_linux_paths():
    from mdb_lanes.execution_environment import intent

    environment = intent()
    environment.update(uv_cache_dir="/data/b/mdb/uv-cache", torch_home="/data/b/mdb/torch",
        extra_model_roots="/data/a/llm-models", python="3.14.6")
    with patch.dict("os.environ", {"MDB_WORKER_UV_CACHE_DIR": "/Users/wrong", "MDB_WORKER_PYTHON": "9.9"}):
        command = L["sealed_worker_command"]({"execution_environment": environment})
    assert command[-1] == "flux_two_pass_campaign.py" and "--offline" in command
    assert command[command.index("--python") + 1] == "3.14.6"
    assert "UV_CACHE_DIR=/data/b/mdb/uv-cache" in command
    assert not any("/Users/" in value for value in command)


def test_scheduler_fallback_is_explicit_and_sealed_endpoint_cannot_drift(monkeypatch):
    monkeypatch.delenv("MRUN_URL", raising=False)
    assert L["scheduler_endpoint"]() == "http://192.0.2.10:9025"
    assert L["scheduler_endpoint"]({"scheduler_url": "http://192.0.2.10:9025"}) == "http://192.0.2.10:9025"
    with pytest.raises(ValueError, match="endpoint differs"):
        L["scheduler_endpoint"]({"scheduler_url": "http://other:9025"})


def test_prior_source_tampering_rejected_and_dirty_live_source_irrelevant(tmp_path, monkeypatch):
    prior, live = tmp_path / "prior", tmp_path / "live"
    (prior / "payload").mkdir(parents=True)
    live.mkdir()
    expected = {}
    for name in L["PRIOR_HELPERS"]:
        raw = ("qualified " + name).encode()
        (prior / "payload" / name).write_bytes(raw)
        (live / name).write_text("unrelated dirty source")
        expected[name] = digest(raw)
    request = {"source_hashes": expected}
    request["request_sha256"] = digest(json.dumps(request, sort_keys=True, allow_nan=False).encode())
    save(prior / "request.json", request)
    monkeypatch.setitem(L["prior_sources"].__globals__, "PRIOR_WORKER_SHA256", expected["flux_final_latent_campaign.py"])
    paths, _ = L["prior_sources"](prior)
    assert all(path.parent == prior / "payload" for path in paths.values())
    (prior / "payload/flux_single_contexts.py").write_text("tampered")
    with pytest.raises(ValueError, match="prior scientific helper differs"):
        L["prior_sources"](prior)


def test_independent_analysis_preserves_old_math_and_explicit_corrected_reader(tmp_path):
    prior, here = tmp_path / "prior", tmp_path / "repo/packages/mdb/qualification"
    here.mkdir(parents=True)
    hashes = {}
    for name in ("flux_reentry_audit_math.py", "analyze_flux_reentry.py", "analyze_flux_step_boundary.py"):
        raw = ("prior math " + name).encode()
        path = prior / "independent-math-freeze" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        hashes[name] = digest(raw)
        (here / name).write_text("dirty live math")
    save(prior / "request.json", {"independent_math_sources": hashes})
    for name in L["NEW_ANALYZERS"]:
        (here / name).write_text("new numerical source " + name)
    def git_show(command, **kwargs):
        assert command == ["git", "show", "44a5215:packages/mdb/qualification/analyze_flux_reentry.py"]
        assert kwargs["cwd"] == here.parents[2]
        return SimpleNamespace(stdout=b"tracked corrected typed-node reader")
    with patch.object(subprocess, "run", side_effect=git_show):
        values, authorities = L["independent_sources"](here, prior)
    assert digest(values["flux_reentry_audit_math.py"]) == hashes["flux_reentry_audit_math.py"]
    assert digest(values["analyze_flux_step_boundary.py"]) == hashes["analyze_flux_step_boundary.py"]
    assert values["analyze_flux_reentry.py"] == b"tracked corrected typed-node reader"
    assert authorities["analyze_flux_reentry.py"]["original_preoutcome_sha256"] == hashes["analyze_flux_reentry.py"]
    assert authorities["analyze_flux_reentry.py"]["authority"] == "corrected reader, tracked Git 44a5215"
    assert set(values) == set(hashes) | set(L["NEW_ANALYZERS"])


def test_installed_public_closure_modules_have_distinct_qualified_source_pins():
    assert L["closure_module_sha256"]() == "45dd999fe54103ca7676248652798dd295fbc727d0fdf38cd912fa48b8011c23"
    assert L["joint_closure_module_sha256"]() == "bb352ae4859335abdd751d33ccc2774fa4d37c53f5167c5012183c693b0d709c"
    assert L["tail_closure_module_sha256"]() == "2788c984045098532009e105219e7c9cfcc38732a54d892bdc296149a979b586"
    assert L["final_closure_module_sha256"]() == "b70f3d68f7fb0b1c0e2892bb7ab4efb8828a906ef80d9acb6f794608d673e579"
    assert L["derived_terminal_module_sha256"]() == "7291e89a5b09823c5f595b3263626b23fb44951f46ef9fa5fd7c59002b8866c8"


def test_refuse_launcher_drift_before_any_admission(tmp_path):
    request = {"launcher_source_sha256": "0" * 64, "source_hashes": {}, "independent_math_sources": {}}
    request["request_sha256"] = digest(json.dumps(request, sort_keys=True, allow_nan=False).encode())
    save(tmp_path / "request.json", request)
    with patch("mdb_lanes.job_support.guarded_mrun_launch") as launch:
        with pytest.raises(ValueError, match="launcher changed"):
            L["submit_staged"](tmp_path)
        launch.assert_not_called()


def test_collect_manifest_binds_new_result_job_and_exact_files(tmp_path):
    request = {"request_sha256": "1" * 64, "source_hashes": {"new.py": "2" * 64}, "config": {"seed": 97}}
    save(tmp_path / "source.json", {"job_id": "job-fixture", "request_sha256": "1" * 64,
        "source_hashes": request["source_hashes"]})
    save(tmp_path / "summary.json", {"job_id": "job-fixture", "request_sha256": "1" * 64})
    save(tmp_path / "plan.json", request["config"])
    save(tmp_path / "transaction/seal.json", {"fixture": True})
    first = C["inventory"](tmp_path)
    save(tmp_path / "remote-manifest.json", {"schema": "mdb-step-boundary-remote-manifest-v1",
        "job_id": "job-fixture", "request_sha256": "1" * 64, "files": first["files"]})
    inventory = C["inventory"](tmp_path)
    assert C["RESULT"] == "flux-two-pass-result"
    assert C["verify_manifest"](tmp_path, inventory, "job-fixture", request)
    (tmp_path / "extra").write_text("undeclared")
    with pytest.raises(ValueError, match="exact result"):
        C["verify_manifest"](tmp_path, C["inventory"](tmp_path), "job-fixture", request)


def test_collection_rejects_symlink_and_wrong_job_state(tmp_path):
    (tmp_path / "target").write_bytes(b"bytes")
    (tmp_path / "alias").symlink_to(tmp_path / "target")
    with pytest.raises(ValueError, match="nonregular"):
        C["inventory"](tmp_path)
    with pytest.raises(ValueError, match="succeeded"):
        C["validate_job"]({"job_id": "job-fixture", "state": "failed"}, "job-fixture", {})



def test_final_collection_limits_and_result_are_distinct_from_old_lane():
    assert C["MAX_TOTAL"] == 14 << 30
    assert C["MAX_MEMBER"] == 1536 << 20
    script = C["remote_script"]("/data/b/mrun-work/job-fixture/flux-two-pass-result")
    assert "MAX_TOTAL=15032385536" in script
    assert "MAX_MEMBER=1610612736" in script
    assert "flux-two-pass-result" in script


def test_inventory_rejects_actual_member_and_total_bound_overflow(tmp_path):
    (tmp_path / "data").write_bytes(b"12345678")
    with pytest.raises(ValueError, match="collection bounds"):
        C["inventory"](tmp_path, max_member=7)
    with pytest.raises(ValueError, match="collection bounds"):
        C["inventory"](tmp_path, max_total=7)


def test_final_weight_reuse_and_forecast_framing_are_bounded_without_duplication():
    config = {"transport_limits": {"max_expanded_bytes": 14 << 30, "max_member_bytes": 1536 << 20},
        "transaction_max_bytes": 1536 << 20}
    result = L["storage_plan"](config)
    assert result["distinct_single_parameter_banks"] == 20
    assert result["complete_passes"] == 2
    assert result["single_banks_reused_across_passes"] == 20
    assert result["new_unique_single_banks_over_prior"] == 0
    assert result["complete_output_registers"] == 52
    assert result["estimated_prediction_bytes_with_allowance"] == 981473792 + (128 << 20)
    assert result["estimated_prediction_bytes_with_allowance"] < result["transaction_max_bytes"] == 1536 << 20


def test_admission_uses_actual900_estimate_and_one_finite_no_retry_lease(tmp_path, monkeypatch):
    monkeypatch.setenv("MRUN_URL", "http://192.0.2.10:9025")
    request = {"launcher_source_sha256":L["sha"](Path(L["submit_staged"].__globals__["__file__"])),
        "source_hashes":{},"independent_math_sources":{},"scheduler_url":"http://192.0.2.10:9025",
        "config":{"model":"tiny-metadata-only"},
        "resource_exception":{"ram_mb":12288,"vram_mb":13000,"disk_gb":16},"needs":{"cuda":True}}
    request["request_sha256"] = digest(json.dumps(request,sort_keys=True,allow_nan=False).encode())
    save(tmp_path/"request.json",request)
    save(tmp_path/"plan.json",request["config"])
    monkeypatch.setitem(L["submit_staged"].__globals__,"sealed_worker_command",lambda _: ["metadata-only-command"])
    with patch("mdb_lanes.job_support.guarded_mrun_launch",return_value="job-metadata-only") as launch:
        result = L["submit_staged"](tmp_path)
    assert result["job_id"] == "job-metadata-only"
    kwargs = launch.call_args.kwargs
    assert kwargs["est_wall_s"] == 900 and kwargs["timeout_s"] == 1350
    assert kwargs["cpu_threads"] == 4 and kwargs["disk_gb"] == 16
    assert kwargs["retry_on_kill"] is False and kwargs["preflight"] is True
    assert "expected900/worker1200/outer1350s" in kwargs["note"]
    assert len(kwargs["note"]) <= 500


def test_staged_plan_carries_both_full_pass_clock_and_block_contracts(tmp_path, monkeypatch):
    here = tmp_path/"repo/packages/mdb/qualification"
    here.mkdir(parents=True)
    launcher = here/"submit_flux_two_pass.py"
    launcher.write_bytes(Path(L["stage"].__globals__["__file__"]).read_bytes())
    worker = here/"flux_two_pass_campaign.py"
    worker.write_text("""SAMPLE_INDICES=[]
IMAGE_SAMPLE_INDICES=[]
def contract(config):
    return {'context':{'seed':109},'block_indices':list(range(20)),
        'logical_steps':[2,3],'branches':[],
        'order':['native','sham','bridge.predicted','full.predicted'],
        'execution_order':['full.predicted','native','sham','bridge.predicted'], 'observation_plan':{},
        'counts':{'adapter_steps':134,'acts':3,'candidate_calls':0,'images':4,'vae_calls':4}}
def validate_config(config):
    assert config['block_indices']==list(range(20))
    assert config['logical_steps']==[2,3]
""")
    local = runpy.run_path(str(launcher))
    monkeypatch.setitem(local["stage"].__globals__,"prior_sources",lambda _: ({},{"request_sha256":"0"*64}))
    monkeypatch.setitem(local["stage"].__globals__,"independent_sources",lambda *_: ({},{}))
    with patch("mdb_lanes.payload.stage_worker") as stage_worker:
        local["stage"](tmp_path/"run",prior_run=tmp_path/"prior")
    config = stage_worker.call_args.kwargs["config"]
    assert config["block_indices"] == list(range(20))
    assert config["logical_steps"] == [2,3]
    assert config["branch_execution_order"] == ["full.predicted","native","sham","bridge.predicted"]
    assert config["selector"] == {"logical_step":2,"phase":"project","index":None}
    assert config["max_adapter_steps"] == 134 and config["max_acts"] == 3
    assert config["transaction_max_bytes"] == 1536 << 20


def test_old_one_gibibyte_transaction_limit_cannot_silently_truncate_two_full_passes():
    config = {"transport_limits": {"max_expanded_bytes": 14 << 30, "max_member_bytes": 1536 << 20},
        "transaction_max_bytes": 1024 << 20}
    with pytest.raises(ValueError,match="custody bounds"):
        L["storage_plan"](config)
