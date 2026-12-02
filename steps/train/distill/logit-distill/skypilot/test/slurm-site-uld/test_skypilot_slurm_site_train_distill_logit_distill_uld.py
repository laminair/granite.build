# SPDX-License-Identifier: Apache-2.0

"""logit-distill under ``loss_arm: uld``, end to end on a SLURM cluster.

logit-distill's JSD build test (slurm-site/, beside this one) proves the step
runs. This one proves the ULD arm TRAINS, and build
SUCCESS alone cannot prove that: a ULD run whose rows all fail to align trains at loss 0.0
and grad_norm 0.0, checkpoints, pushes, and succeeds. So after the build, and before the
pushed checkpoint is deleted, the test reads that checkpoint's ``trainer_state.json``. At
every logged step it requires a positive loss and grad_norm, rows that reached alignment,
and an unaligned rate and a truncation rate of exactly 0. All 48 corpus rows align under
this config, measured on CPU through the step's renderer and then gold.py with these
tokenizers.

The fixture repeats the JSD fixture's inputs and settings, and adds ``loss_arm: uld`` and
the ``last_message_only: true`` that arm requires. The step refuses to render uld without
it, and emits it off-policy for that arm alone. Without it, this run trained at zero on
the images at ebb5a61c and reported success, which is the failure the #760 review
found. The trained check would fail that run independently of the alignment guard, which
now stops it at step 1.

Inputs are PRIVATE ``ibm-granite/gb-step-*-buildtest-inputs-*`` datasets, so the space's
``HF_TOKEN`` must be able to read ``ibm-granite``. Outputs are pushed to per-run private
``gb-step-*-buildtest-output-*`` datasets in ``GBTEST_HF_PUSH_ORG``, which the mixin
checks landed and then deletes. That needs an ``HF_TOKEN`` that can write and delete
there; this test also reads the output back.

Run it from the step directory::

    make -C steps/train/distill/logit-distill/skypilot test-env SITE=<site file>
    GB_ENVIRONMENT=STANDALONE make -C steps/train/distill/logit-distill/skypilot test TESTS=test/slurm-site-uld

**Real cluster.** Extended-suite only, with the same environment and skip conditions
as the JSD build test. The environment is ``file:site-env``: the shared SLURM template
(recipes/environments/skypilot-slurm.template.yaml) rendered with your site file by
``make -C steps/train/distill/logit-distill/skypilot test-env SITE=<site file>``, which
renders the published copy under test-data/steps/ too. Skips until it is rendered and
the local space holds the SSH key secret it names (the site file's
``SSH_KEY_SECRET``; ``gb secret create <name> --from-file <private key>``), and in
SPS CI/CD.
"""

import json
import os
import re
from pathlib import Path

import pytest
from libgbtest.buildrunner.buildtest import (
    AbstractYamlBuildRunnerTest,
    get_test_data_dir_for,
)
from libgbtest.constants import extended_testing_only
from libgbtest.hfpush import HfPushCleanupMixin
from libgbtest.site_env import site_env_skip

pytestmark = pytest.mark.skypilot_integration

_CHECKPOINT_REPO = re.compile(
    r"hf://huggingface\.co/datasets/([\w.-]+/[\w.-]*logit-distill-uld-checkpoint[\w.-]+)"
)
_RATE = "train/alignment_unaligned_rate"
_TRUNCATION = "train/alignment_truncation_rate"
_ROWS = "train/alignment_rows"


class _TrainedCheckMixin(AbstractYamlBuildRunnerTest):
    """After a successful build, require that the pushed checkpoint actually trained.

    Sits between HfPushCleanupMixin and the base class in the MRO, so it runs inside the
    mixin's try: after the push is verified, before the dataset is deleted.
    """

    def _run_yaml_spec(self, test_key: str, test_cancel: bool) -> None:
        super()._run_yaml_spec(test_key, test_cancel)
        if test_cancel:
            return
        from huggingface_hub import HfApi, hf_hub_download

        rendered = Path(self._build_yaml_override).read_text(encoding="utf-8")
        repos = _CHECKPOINT_REPO.findall(rendered)
        assert len(repos) == 1, f"expected one checkpoint output, found {repos}"
        repo = repos[0]
        token = os.environ.get("HF_TOKEN") or None
        files = HfApi(token=token).list_repo_files(repo, repo_type="dataset")
        states = sorted(
            (f for f in files if f.endswith("trainer_state.json")),
            key=lambda f: [int(n) for n in re.findall(r"checkpoint-(\d+)", f)] or [0],
        )
        assert states, f"no trainer_state.json in {repo}: {files}"
        path = hf_hub_download(repo, states[-1], repo_type="dataset", token=token)
        history = json.loads(Path(path).read_text(encoding="utf-8"))["log_history"]
        logged = [h for h in history if "loss" in h and "grad_norm" in h]
        assert logged, f"no training log lines in {states[-1]}: {history}"
        for h in logged:
            step = h.get("step")
            assert h["loss"] > 0.0, f"step {step}: loss {h['loss']}, trained on nothing"
            assert (
                h["grad_norm"] > 0.0
            ), f"step {step}: grad_norm {h['grad_norm']}, trained on nothing"
            # The guard logs its keys only when some row reached ULD alignment since the
            # previous line; the trainer logs the truncation rate under the same condition.
            # So a missing key means no row reached alignment (no completion on either side),
            # or an image that predates the guard (before 534644e8).
            for key in (_RATE, _TRUNCATION):
                assert key in h, (
                    f"step {step}: {key} not logged: no row reached ULD alignment since the "
                    "previous log line, or the image predates the alignment guard"
                )
                assert h[key] == 0.0, f"step {step}: {key} = {h[key]}"
            assert h[_ROWS] > 0, f"step {step}: {_ROWS} = {h[_ROWS]}"


@extended_testing_only
# No xdist_group: skypilot_integration already puts it in the serialized
# "skypilot" group, and under --dist=loadgroup any other group is a UsageError.
@site_env_skip(__file__)
@pytest.mark.skipif(
    os.environ.get("RUNNING_IN_CICD", "False").lower() == "true",
    reason="No site file or cluster SSH key on SPS CI/CD hosts",
)
class TestSkypilotSlurmSiteTrainDistillLogitDistillUld(
    HfPushCleanupMixin, _TrainedCheckMixin, AbstractYamlBuildRunnerTest
):
    """logit-distill with loss_arm: uld on a SLURM cluster, via Pyxis."""

    def _get_yaml_spec_dir(self) -> Path:
        """Return the fixture dir holding build.yaml, buildtest.yaml and site-env/."""
        return get_test_data_dir_for(__file__)

    @pytest.mark.timeout(14700)  # above buildtest.yaml's timeout_minutes (240)
    def test_runner(self):
        """Run the build, then require that it trained."""
        super().test_runner()
