# Repository-level verification entry point.
#
# `make verify` regenerates the manuscript tables/claims from committed
# artifact bundles (paper_build/build.py), checks the claims registry, and
# compiles both manuscripts. The manuscript sources under paper/ are kept
# local-only (gitignored) for double-blind review; in a clean clone verify the
# committed artifact bundles directly with their own --check commands:
#   uv run python fixed_case_studies/paper_tables/build.py --check
#   uv run python fixed_case_studies/p2_3_evidence/build.py --check
#   uv run python fixed_case_studies/jss_paper/build.py --check
#   uv run python fixed_case_studies/stocks/17_scaling_sensitivity.py --check   # clean clone or complete local data/results tree; a partial local data tree fails loudly naming the file count

.PHONY: verify paper-tables check-claims

verify:
	@test -f paper/main/paper.tex || { echo "paper/ is local-only and absent in this checkout; run bundle --check commands instead"; exit 1; }
	uv run python paper_build/build.py
	uv run python paper_build/build.py --check
	uv run python paper/claims_check.py
	$(MAKE) -C paper all

paper-tables:
	uv run python paper_build/build.py

check-claims:
	uv run python paper/claims_check.py
