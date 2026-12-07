# SPDX-License-Identifier: Apache-2.0

"""logit-distill's in-allocation on-policy split, end to end on a SLURM cluster.

The off-policy slurm-site build test (beside this one) proves the step trains with
every node a trainer. This one proves the split: with ``vllm_num_servers: 1`` and
the optional ``vllm`` input unbound, the LAST of the two nodes serves the student
under vLLM and the other trains on the student's own rollouts from it (``lmbda:
1.0``). Two optimizer steps train the retagged 350m against the pinned
granite-4.1-3b, and rank 0 pushes the checkpoint.

The split is what #776 and #775 are about, and a green build is the proof the two
nodes reached each other: the serving node binds its OWN address (#775), and the
trainer is told that address on gold.py's command line and waits for the server's
/health before it launches (#776). Before that fix the server bound 0.0.0.0 and
the trainer fell back to trl's default host, which as a client address is the
trainer's own node, where no server runs -- the run died in trl's 240 s client
wait, less than a cold model load. Here the health gate passes, training runs
through the server, and the checkpoint is pushed.

The geometry is the slurm-site test's per-node size on a second node: 2 H200 per
node, so one node trains 2 data-parallel ranks under ZeRO-3 and the other serves
the student on its 2 GPUs. The renderer refuses the split on a single node, so two
nodes is the smallest allocation that can prove it. Everything else -- the 48-row
corpus, 2 optimizer steps, one save at the last step, the LR schedule and beta --
is the slurm-site fixture's, so the on-policy split is the only thing this run
differs in.

Inputs are PRIVATE
``ibm-granite/gb-step-*-buildtest-inputs-*`` datasets, so the space's
``HF_TOKEN`` must be able to read ``ibm-granite``.
Outputs are pushed to per-run private ``gb-step-*-buildtest-output-*`` datasets in
``GBTEST_HF_PUSH_ORG``, which the mixin checks landed and then
deletes. That needs an ``HF_TOKEN`` that can write and delete there.

Run it from the step directory::

    make -C steps/train/distill/logit-distill/skypilot test-env SITE=<site file>
    GB_ENVIRONMENT=STANDALONE make -C steps/train/distill/logit-distill/skypilot test TESTS=test/slurm-site-onpolicy

**Real cluster.** Extended-suite only, with the same environment and skip
conditions as the off-policy build test. The environment is ``file:site-env``: the
shared SLURM template (recipes/environments/skypilot-slurm.template.yaml) rendered
with your site file by ``make -C steps/train/distill/logit-distill/skypilot
test-env SITE=<site file>``, which renders the published copy under test-data/steps/
too. Skips until it is rendered and the local space holds the SSH key secret it
names (the site file's ``SSH_KEY_SECRET``; ``gb secret create <name> --from-file
<private key>``), and in SPS CI/CD.
"""

import os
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


@extended_testing_only
# No xdist_group: skypilot_integration already puts it in the serialized
# "skypilot" group, and under --dist=loadgroup any other group is a UsageError.
@site_env_skip(__file__)
@pytest.mark.skipif(
    os.environ.get("RUNNING_IN_CICD", "False").lower() == "true",
    reason="No site file or cluster SSH key on SPS CI/CD hosts",
)
class TestSkypilotSlurmSiteTrainDistillLogitDistillOnpolicy(
    HfPushCleanupMixin, AbstractYamlBuildRunnerTest
):
    """logit-distill's in-allocation on-policy split on a SLURM cluster, via Pyxis."""

    def _get_yaml_spec_dir(self) -> Path:
        """Return the fixture dir holding build.yaml, buildtest.yaml and site-env/."""
        return get_test_data_dir_for(__file__)

    @pytest.mark.timeout(14700)  # above buildtest.yaml's timeout_minutes (240)
    def test_runner(self):
        """Run the happy-path build with room for the buildtest timeout."""
        super().test_runner()
