"""Protocol and coverage regression tests; no GPU and no oracle results."""
from pathlib import Path
from cakev_verify.job_adapter import check_job
from cakev_verify.result import VerifyResult, Status, Diagnostic, Code

def job(grid=(1,1,1)):
    return dict(reference_ptx='r.ptx', candidate_ptx='c.ptx', reference_entry='r',candidate_entry='c',
                timeout_s=10, annotations=dict(grid_dim=list(grid),block_dim=[128,1,1],
                reference_block_dim=[256,1,1],outputs=['Out'],ptx_parameters=[
                    dict(name='X',role='input',shape=[127],ptx_param_index=0),
                    dict(name='Out',role='output',shape=[127],ptx_param_index=1)]))

def test_multiblock_never_passes(monkeypatch):
    def forbidden(*args,**kwargs):raise AssertionError('must reject before verification')
    monkeypatch.setattr('cakev_verify.job_adapter.run_compare',forbidden)
    assert check_job(job((2,1,1)))['verdict']=='unsupported'

def test_distinct_launches_and_real_result_mapping(monkeypatch):
    def compare(ref,cand,outputs,timeout):
        assert ref.block==(256,1,1) and cand.block==(128,1,1)
        assert ref.params==cand.params
        assert outputs==['Out'] and timeout==10
        return VerifyResult(Status.EQUIVALENT)
    monkeypatch.setattr('cakev_verify.job_adapter.run_compare',compare)
    assert check_job(job())['verdict']=='equivalent'

def test_out_of_bounds_not_generic_inequivalence(monkeypatch):
    monkeypatch.setattr('cakev_verify.job_adapter.run_compare',lambda *a,**k:
        VerifyResult.from_diagnostics([Diagnostic.make(Code.OUT_OF_BOUNDS,'bad index')]))
    assert check_job(job())['verdict']=='out_of_bounds'

def test_timeout_fails_closed(monkeypatch):
    monkeypatch.setattr('cakev_verify.job_adapter.run_compare',lambda *a,**k: VerifyResult(Status.TIMEOUT))
    assert check_job(job())['verdict']=='timeout'
