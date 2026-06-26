# Data Collection Workflow

This project should not rely on a single LLM guess for data collection.
The intended workflow is:

1. **Feature request**
   - A mutation proposes a variable with economic meaning, expected direction, source candidates, transformation, and release-lag assumption.

2. **Existing feature check**
   - Code checks exact available features.
   - The data planner may semantically map the request to a registered feature or known alias, but code verifies the canonical target exists.

3. **Source discovery**
   - If no safe mapping exists, the LLM must list plausible public data sources/endpoints.
   - For each source it states:
     - exact domain/endpoint,
     - expected payload fields or CSV columns,
     - why the source could contain the variable,
     - a source probe the collector will perform.

4. **Predefined data quality standard**
   - Before code execution, the plan records:
     - required columns,
     - date and available-date semantics,
     - frequency,
     - minimum coverage,
     - missing-rate gate,
     - transformation,
     - no-lookahead rule.

5. **Multiple collector candidates**
   - The LLM may return up to three ranked collector candidates.
   - Each candidate is saved as an artifact and statically checked.
   - Execution tries candidates in rank order.

6. **Sandboxed execution and validation**
   - Generated code runs in a restricted namespace.
   - Output must include `date`, the requested variable, and preferably `available_date`.
   - Alignment uses `available_date <= prediction_date`.
   - Validation checks missing rate, timestamps, no future leakage, simple outliers, and coverage.

7. **Catalog and feedback**
   - Passed features are added to `collected_features.json/md`.
   - Failed collectors remain in `data_plans.json`, generated collector artifacts, and validation reports.
   - The next mutator sees the available feature catalog and pending failures, but it is still allowed to request new data when economically justified.

The LLM can propose data sources and code, but statistical code decides whether the data is usable.
