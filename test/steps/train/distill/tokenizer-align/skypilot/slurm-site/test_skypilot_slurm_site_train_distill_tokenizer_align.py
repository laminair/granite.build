# SPDX-License-Identifier: Apache-2.0

"""tokenizer-align end to end on a SLURM cluster.

SUCCESS proves that the CPU image retags the public granite-4.0-h-350m onto the pinned granite-4.1-3b's
tokenizer,
installs the generation chat template, passes its four post-conditions, and pushes
all three artifacts (an output the template failed to declare is dropped with no
error, so the count is the point).

Inputs are PRIVATE
``ibm-granite/gb-step-*-buildtest-inputs-*`` datasets, so the space's
``HF_TOKEN`` must be able to read ``ibm-granite``.
Outputs are pushed to per-run private ``gb-step-*-buildtest-output-*`` datasets in
``GBTEST_HF_PUSH_ORG``, which the mixin checks landed and then
deletes. That needs an ``HF_TOKEN`` that can write and delete there.

Run it from the step directory::

    make -C steps/train/distill/tokenizer-align/skypilot test-env SITE=<site file>
    GB_ENVIRONMENT=STANDALONE make -C steps/train/distill/tokenizer-align/skypilot test TESTS=test/slurm-site

**Real cluster.** Extended-suite only. The environment is ``file:site-env``: the
shared SLURM template (recipes/environments/skypilot-slurm.template.yaml) rendered
with your site file by ``make -C steps/train/distill/tokenizer-align/skypilot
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
class TestSkypilotSlurmSiteTrainDistillTokenizerAlign(
    HfPushCleanupMixin, AbstractYamlBuildRunnerTest
):
    """tokenizer-align on a SLURM cluster, via Pyxis."""

    def _get_yaml_spec_dir(self) -> Path:
        """Return the fixture dir holding build.yaml, buildtest.yaml and site-env/."""
        return get_test_data_dir_for(__file__)

    @pytest.mark.timeout(11100)  # above buildtest.yaml's timeout_minutes (180)
    def test_runner(self):
        """Run the happy-path build with room for the buildtest timeout."""
        super().test_runner()
