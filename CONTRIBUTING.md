# Contributing to EV Grid Advisory

Thank you for your interest in contributing! This document provides guidelines for participating in the project.

## 📋 Table of Contents

1. [Code of Conduct](#code-of-conduct)
2. [Getting Started](#getting-started)
3. [Development Workflow](#development-workflow)
4. [Code Standards](#code-standards)
5. [Testing](#testing)
6. [Pull Request Process](#pull-request-process)
7. [Reporting Issues](#reporting-issues)

---

## Code of Conduct

This project adheres to the [Contributor Covenant](https://www.contributor-covenant.org/). By participating, you agree to:

- Use welcoming and inclusive language
- Be respectful of different viewpoints and experiences
- Accept constructive criticism gracefully
- Focus on what is best for the community
- Show empathy towards other community members

---

## Getting Started

### 1. Fork & Clone

```bash
# Fork on GitHub, then:
git clone https://github.com/your-username/ev-grid-advisory.git
cd ev-grid-advisory

# Add upstream remote
git remote add upstream https://github.com/original-owner/ev-grid-advisory.git
```

### 2. Set Up Development Environment

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# or: .venv\Scripts\Activate.ps1  # Windows

# Install with dev dependencies
pip install -e ".[dev]"

# Install pre-commit hooks (optional but recommended)
pre-commit install
```

### 3. Create Feature Branch

```bash
# Update main
git fetch upstream
git checkout main
git merge upstream/main

# Create feature branch
git checkout -b feat/your-feature

# Or for other types
git checkout -b fix/bug-description
git checkout -b docs/documentation-update
```

---

## Development Workflow

### Code Style

**Python:**
- Follow [PEP 8](https://www.python.org/dev/peps/pep-0008/)
- Add type hints to all functions
- Use descriptive variable names (no abbreviations unless obvious)
- Maximum line length: 100 characters

**Example:**

```python
# ✅ Good
def compute_zone_stress(
    zone_id: int,
    scenario_result: ScenarioStressResult,
    grid_index: GridIndex,
) -> Dict[str, float]:
    """
    Compute aggregated stress metrics for a spatial zone.
    
    Args:
        zone_id: Spatial zone identifier (0-19)
        scenario_result: Physics simulation output
        grid_index: Spatial clustering object
    
    Returns:
        Dictionary with keys: v_min, tier, buses_violation, etc.
    
    Raises:
        ValueError: If zone_id is out of bounds
    """
    zone_buses = grid_index.buses_in_zone(zone_id)
    voltages = [scenario_result.v_min_trace[b] for b in zone_buses]
    return {
        'v_min': min(voltages),
        'v_max': max(voltages),
        'tier': determine_tier(min(voltages)),
    }

# ❌ Avoid
def get_z_stress(z, res, idx):
    """Get zone stress."""  # Unclear
    return {}  # No implementation hint
```

### Formatting

**Automatic formatting:**

```bash
# Use black for consistent formatting
black offline/ tests/

# Use isort for import organization
isort offline/ tests/

# Type checking
mypy offline/ tests/ --strict

# Linting
flake8 offline/ tests/ --max-line-length=100
```

---

## Testing

### Writing Tests

All new code must include tests. Test file should match module name:

```
Module: offline/stress_score.py
Tests:  tests/test_stress_score.py
```

**Example test:**

```python
import pytest
from offline.stress_score import StressScorer, StressTierEnum
from tests.fixtures import create_test_result

class TestStressScorer:
    """Tests for StressScorer class."""
    
    def test_tier_classification_safe(self):
        """SAFE tier: V > 0.97 p.u."""
        scorer = StressScorer()
        result = create_test_result(v_min=0.98)
        
        scored = scorer.score_scenario(result)
        
        assert scored.overall_tier == StressTierEnum.SAFE
    
    def test_tier_classification_violation(self):
        """VIOLATION tier: V < 0.95 p.u."""
        scorer = StressScorer()
        result = create_test_result(v_min=0.94)
        
        scored = scorer.score_scenario(result)
        
        assert scored.overall_tier == StressTierEnum.VIOLATION
        assert scored.overall_tier != StressTierEnum.SAFE
    
    def test_pi_calculation_correctness(self):
        """PI score matches mathematical definition."""
        scorer = StressScorer()
        result = create_test_result(v_min=0.93)  # Violation by 0.02
        
        scored = scorer.score_scenario(result)
        
        # PI = (0.02 / 0.05)^2 = 0.16
        expected_pi = (0.02 / 0.05) ** 2
        assert abs(scored.peak_voltage_severity - expected_pi) < 1e-6
```

### Running Tests

```bash
# Run all tests
pytest tests/

# Run with coverage
pytest tests/ --cov=offline --cov-report=html

# Run specific test
pytest tests/test_stress_score.py::TestStressScorer::test_pi_calculation_correctness -v

# Run with print statements
pytest tests/ -s

# Stop on first failure
pytest tests/ -x
```

**Coverage Requirements:**
- Minimum 80% coverage for new code
- All critical paths tested
- Edge cases covered

---

## Code Review Checklist

Before submitting a PR, ensure:

### Functionality
- [ ] Code works locally (`pytest tests/` passes)
- [ ] No breaking changes to public API
- [ ] All edge cases handled
- [ ] Documentation updated

### Code Quality
- [ ] Type hints on all functions (`mypy` passes)
- [ ] Follows PEP 8 (`flake8` passes)
- [ ] Formatted with `black`
- [ ] No unused imports or variables

### Testing
- [ ] New functions have tests
- [ ] Tests pass (`pytest`)
- [ ] Coverage >80% (`pytest --cov`)
- [ ] Edge cases tested

### Documentation
- [ ] Docstrings for public functions
- [ ] README updated if user-facing
- [ ] CHANGELOG.md entry added
- [ ] Comments for complex logic

---

## Pull Request Process

### 1. Push Your Changes

```bash
git add .
git commit -m "feat: add stress validator to physics loop"
git push origin feat/your-feature
```

### 2. Create Pull Request (on GitHub)

**Title:** Follow semantic format
```
feat: add stress validator to physics loop
fix: correct V_min threshold comparison
docs: improve installation guide
perf: optimize matrix multiplication
refactor: extract zone aggregation logic
test: add edge case tests for PI calculation
```

**Description template:**
```markdown
## Description
Brief explanation of what this PR does.

## Related Issue
Closes #123

## Changes
- Added stress validator module
- Updated physics loop to call validator
- Added 5 tests for edge cases

## Testing
- [x] All tests pass
- [x] Coverage >80%
- [x] Related scenarios tested

## Checklist
- [x] Code follows style guidelines
- [x] Type hints on all new functions
- [x] Tests added/updated
- [x] Documentation updated
- [x] Commit messages descriptive
```

### 3. Review Process

Maintainers will:
1. ✅ Check code quality (style, types, tests)
2. ✅ Verify testing (>80% coverage, all tests pass)
3. ✅ Test on multiple Python versions (3.8, 3.9, 3.10, 3.11)
4. ✅ Review design decisions
5. ✅ Approve or request changes

**Approval requirements:**
- ✅ All CI checks passing
- ✅ At least 2 approvals
- ✅ No blocking comments
- ✅ Code coverage maintained

### 4. Merge

Once approved, maintainer will merge to `main`. Your changes will be:
- Included in next release
- Eligible for Zenodo archival
- Part of official citation

---

## Commit Message Format

Use **semantic commit messages**:

```
<type>: <subject>

<body>

<footer>
```

### Types
- `feat:` New feature
- `fix:` Bug fix
- `docs:` Documentation only
- `test:` Test addition/modification
- `perf:` Performance improvement
- `refactor:` Code reorganization (no behavior change)
- `ci:` CI/CD changes

### Examples

```
feat: add OPF repair oracle for voltage violations

Implement heuristic demand shedding strategy to fix
violations without expensive full OPF. Reduces computation
time by 5x while maintaining 95% accuracy.

- Adds OPFRepairOracle class
- Implements demand shedding algorithm
- Adds 8 test cases
- Updates docstrings

Closes #42
```

```
fix: correct V_min threshold comparison in tier classification

The comparison was using > instead of >= for the 0.95 p.u.
threshold, causing off-by-one errors.

Closes #15
```

---

## Reporting Issues

### Bug Reports

Use [GitHub Issues](https://github.com/AnsR10S/ev-grid-advisory/issues) with:

**Title:** Descriptive, specific
```
AC-PF solver diverges on scenario s_0500
```

**Template:**
```markdown
## Description
Brief description of the issue.

## Steps to Reproduce
1. Load network
2. Run scenario with N=500
3. Observe divergence

## Expected Behavior
Solver converges within 10 iterations

## Actual Behavior
Solver exceeds 100 iterations, returns NaN

## Environment
- Python: 3.10
- Pandapower: 2.11
- OS: Ubuntu 20.04

## Error Output
```
Paste full traceback here
```

## Additional Context
Occurs only with load_proportional placement policy
```

### Feature Requests

**Title:** Descriptive, outcome-focused
```
Implement voltage-dependent EV charging (smart charging)
```

**Template:**
```markdown
## Is your feature request related to a problem?
Describe the problem you're solving.

## Proposed Solution
How should it work? Include examples if helpful.

## Alternative Solutions
Any other approaches considered?

## Additional Context
Links, references, or relevant information
```

---

## Development Tips

### Performance Profiling

```python
import cProfile
import pstats

cProfile.run('physics_runner.run_scenario(scenario)', 'stats')
stats = pstats.Stats('stats')
stats.sort_stats('cumulative').print_stats(10)
```

### Debugging

```python
# Add breakpoints with debugger
import pdb; pdb.set_trace()

# Or use VS Code debugger (recommended)
# Add to launch.json, then press F5
```

### Documentation Locally

```bash
# Generate from docstrings
pdoc --html offline/ --output-dir docs/

# View in browser
open docs/offline.html
```

---

## Getting Help

- **Technical Questions:** [GitHub Discussions](https://github.com/AnsR10S/ev-grid-advisory/discussions)
- **Documentation:** Check [Docs/](Docs/) folder
- **Examples:** See [notebooks/phase1.ipynb](notebooks/phase1.ipynb)
- **Maintainers:** [Raya ElSaid (@AnsR10S)](https://github.com/AnsR10S) / [Youssef Azzam (@Youssef-Azzam)](https://github.com/Youssef-Azzam) (via [GitHub Issues](https://github.com/AnsR10S/ev-grid-advisory/issues))

---

## License

By contributing, you agree that your contributions will be licensed under the same MIT License that covers the project.

---

<div align="center">

Thank you for making EV Grid Advisory better! ⚡

</div>