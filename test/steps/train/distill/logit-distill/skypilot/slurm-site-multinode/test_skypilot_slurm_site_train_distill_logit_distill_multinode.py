# SPDX-License-Identifier: Apache-2.0

"""logit-distill across two nodes, end to end on a SLURM cluster.

The single-node slurm-site build test (beside this one) proves the step runs on one
node. This one carries the multi-node proof of the retired LSF build test: two nodes
are allocated, each gets its own rank through SkyPilot's generic topology vars,
DeepSpeed ZeRO-3 spans both, two optimizer steps train the retagged 350m against
the pinned granite-4.1-3b through live cross-node collectives, and rank 0 alone
pushes the checkpoint. The NCCL settings (INIT,NET logging, a 10-minute collective
timeout, monitoring on) are what make a stalled cross-node collective fail loudly
instead of hanging the allocation with nothing to read.

The LSF test staged its reference pair and a 2000-row corpus from a shared
filesystem; those paths are gone, so this fixture binds the same hf:// student,
teacher and corpus the slurm-site test uses, and with them that fixture's training
config -- the LR schedule, beta and response_template calibrated for this pair, and
one save at the last step for the 48-row corpus.

Inputs are PRIVATE
``ibm-granite/gb-step-*-buildtest-inputs-*`` datasets, so the space's
``HF_TOKEN`` must be able to read ``ibm-granite``.
Outputs are pushed to per-run private ``gb-step-*-buildtest-output-*`` datasets in
``GBTEST_HF_PUSH_ORG``, which the mixin checks landed and then
deletes. That needs an ``HF_TOKEN`` that can write and delete there.

Run it from the step directory::

    make -C steps/train/distill/logit-distill/skypilot test-env SITE=<site file>
    GB_ENVIRONMENT=STANDALONE make -C steps/train/distill/logit-distill/skypilot test TESTS=test/slurm-site-multinode

**Real cluster.** Extended-suite only, with the same environment and skip
conditions as the single-node build test. The environment is ``file:site-env``: the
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
class TestSkypilotSlurmSiteTrainDistillLogitDistillMultinode(
    HfPushCleanupMixin, AbstractYamlBuildRunnerTest
):
    """logit-distill across two nodes on a SLURM cluster, via Pyxis."""

    def _get_yaml_spec_dir(self) -> Path:
        """Return the fixture dir holding build.yaml, buildtest.yaml and site-env/."""
        return get_test_data_dir_for(__file__)

    @pytest.mark.timeout(14700)  # above buildtest.yaml's timeout_minutes (240)
    def test_runner(self):
        """Run the happy-path build with room for the buildtest timeout."""
        super().test_runner()
