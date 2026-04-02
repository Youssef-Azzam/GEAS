
import json
import numpy as np
import uuid
import os
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Callable, Any, Tuple
from offline.ev_placement.candidates import (
    GetCandidateBuses,
    rank_buses_by_headroom,
    HeadroomPool,
    SamplingPolicy,
)


# =============================================================================
# PHASE 1 ARCHITECTURE: COUNT-GROWTH SCENARIO GENERATION
# =============================================================================

@dataclass
class CountGrowthConfig:
    """
    Configuration for count-growth scenario generation.
    
    Per Phase 1 Architecture Section 3.3:
    - PRIMARY penetration knob is N_sessions (count), NOT α
    - α is ONLY for fine-tuning around target stress via bracket search
    
    CRITICAL: Do NOT use α as the main stress ramp. That creates:
    - Monotonic escalation into absurd overload
    - Poor diversity (same placement, just bigger)
    - Unrealistic late scenarios
    """
    
    # Count-growth settings
    n_sessions_min: int = 5
    n_sessions_max: int = 50
    n_sessions_steps: int = 10  # How many N values to test
    
    # Site mix (proportion of sessions from each site)
    site_mix: Dict[str, float] = field(default_factory=lambda: {
        'caltech': 0.5,
        'jpl': 0.3,
        'office_01': 0.2,
    })
    
    # Time placement settings
    use_acn_time_distribution: bool = True  # Sample arrival times from ACN hour/minute dist
    time_jitter_minutes: int = 15  # Random jitter around sampled time
    
    # Spatial placement policy
    placement_policy: str = "load_proportional"  # "uniform", "load_proportional", "headroom_guided"
    
    # Alpha fine-tuning - TIGHT BRACKET ONLY
    # α should stay in a narrow range to preserve realism
    alpha_min: float = 0.9
    alpha_max: float = 1.1  # Reduced from 1.5 to prevent runaway
    alpha_bracket_steps: int = 5
    
    # Target tier mix for feedback control
    target_tier_mix: Dict[str, float] = field(default_factory=lambda: {
        'safe': 0.30,
        'near': 0.40,
        'violation': 0.30,
    })
    
    # Binary search settings for bracket search
    search_tolerance: float = 0.05
    max_search_iterations: int = 8
    
    # Feedback control (closed-loop generation)
    use_feedback_control: bool = True
    feedback_adjust_n: bool = True  # Adjust N_sessions based on tier distribution
    feedback_adjust_pool: bool = True  # Shift bus pool based on tier distribution


@dataclass
class SpatialPlacementPolicy:
    """
    Spatial placement policy for EV session assignment.
    
    Per Phase 1 Architecture Section 3.3.1:
    - Load-proportional: P(bus) ∝ P_nominal_load(bus)
    - Headroom-guided: P(bus) ∝ headroom(bus) = thermal_limit - current_loading
    """
    
    policy: str  # "uniform", "load_proportional", "headroom_guided"
    bus_weights: Optional[np.ndarray] = None  # Precomputed weights
    
    @classmethod
    def uniform(cls, buses: List[int]) -> 'SpatialPlacementPolicy':
        """Uniform random placement."""
        weights = np.ones(len(buses))
        return cls(policy="uniform", bus_weights=weights / weights.sum())
    
    @classmethod
    def load_proportional(cls, buses: List[int], nominal_loads_kw: Dict[int, float]) -> 'SpatialPlacementPolicy':
        """Weight by nominal load at each bus."""
        weights = np.array([max(nominal_loads_kw.get(b, 0.1), 0.1) for b in buses])
        return cls(policy="load_proportional", bus_weights=weights / weights.sum())
    
    @classmethod
    def headroom_guided(cls, buses: List[int], headroom_kw: Dict[int, float]) -> 'SpatialPlacementPolicy':
        """Weight by available headroom (favor buses with more margin)."""
        weights = np.array([max(headroom_kw.get(b, 0.1), 0.1) for b in buses])
        return cls(policy="headroom_guided", bus_weights=weights / weights.sum())
    
    def sample_buses(
        self,
        n: int,
        buses: List[int],
        rng: np.random.Generator,
    ) -> List[int]:
        """Sample n buses according to policy weights."""
        if self.bus_weights is None:
            # Fallback to uniform
            indices = rng.choice(len(buses), size=n, replace=True)
        else:
            indices = rng.choice(len(buses), size=n, replace=True, p=self.bus_weights)
        return [buses[i] for i in indices]


class CountGrowthScenarioFactory:
    """
    Scenario factory with N_sessions as PRIMARY penetration knob.
    
    Phase 1 Architecture Key Requirements:
    1. Count-growth: Vary N_sessions from n_min to n_max
    2. Site mixing: Maintain target site mix (caltech/jpl/office_01)
    3. Time placement: Preserve ACN hour/minute arrival distributions
    4. Spatial placement: load-proportional or headroom-guided
    5. α bracket search: ONLY for fine-tuning around target stress
    
    Usage:
        factory = CountGrowthScenarioFactory(ev_library, grid_index, config)
        scenarios = factory.generate_count_growth_sweep(...)
    """
    
    def __init__(
        self,
        ev_library,  # EVLibrary instance
        bus_candidates: List[int],
        config: Optional[CountGrowthConfig] = None,
        placement_policy: Optional[SpatialPlacementPolicy] = None,
        seed: int = 42,
    ):
        self.ev_library = ev_library
        self.bus_candidates = list(bus_candidates)
        self.config = config or CountGrowthConfig()
        self.placement_policy = placement_policy or SpatialPlacementPolicy.uniform(bus_candidates)
        self.rng = np.random.default_rng(seed)
    
    def _sample_site(self) -> str:
        """Sample a site according to site mix."""
        sites = list(self.config.site_mix.keys())
        probs = np.array([self.config.site_mix.get(s, 0) for s in sites])
        probs = probs / probs.sum()
        return self.rng.choice(sites, p=probs)
    
    def _sample_arrival_offset(self, horizon_steps: int) -> int:
        """
        Sample arrival time offset within horizon.
        
        If using ACN time distribution, this samples from the hour distribution
        and converts to step offset.
        """
        if self.config.use_acn_time_distribution and hasattr(self.ev_library, 'arrival_hour_dist'):
            # Sample hour from ACN distribution
            hour = self.rng.choice(24, p=self.ev_library.arrival_hour_dist)
            minute = self.rng.choice(60, p=self.ev_library.arrival_minute_dist)
            
            # Add jitter
            jitter = self.rng.integers(-self.config.time_jitter_minutes, self.config.time_jitter_minutes + 1)
            minute = max(0, min(59, minute + jitter))
            
            # Convert to step offset (assuming 15-min steps)
            # For a 24h horizon, hour 0 = step 0, hour 23 = step 92
            step = hour * 4 + minute // 15
            
            # Clamp to first 2/3 of horizon so sessions can complete
            max_start = max(1, int(horizon_steps * 0.67))
            return min(step, max_start)
        else:
            # Random uniform in first half of horizon
            return int(self.rng.integers(0, max(1, horizon_steps // 2)))
    
    def generate_scenario_spec(
        self,
        n_sessions: int,
        feeder_id: str,
        start_step: int,
        horizon_steps: int,
        alpha: float = 1.0,
    ) -> Dict[str, Any]:
        """
        Generate a single scenario specification.
        
        Args:
            n_sessions: Number of EV sessions to place
            feeder_id: Grid feeder identifier
            start_step: Starting timestep in profile year
            horizon_steps: Number of timesteps in scenario
            alpha: Power scaling factor (default 1.0)
        
        Returns:
            Scenario spec dict ready for physics runner
        """
        spec = {
            "scenario_id": str(uuid.uuid4()),
            "feeder_id": feeder_id,
            "start_step": start_step,
            "horizon_steps": horizon_steps,
            "n_sessions": n_sessions,
            "alpha": alpha,
            "site_mix": dict(self.config.site_mix),
            "placement_policy": self.placement_policy.policy,
            "evs": [],
        }
        
        # Track actual site distribution
        site_counts = {site: 0 for site in self.config.site_mix.keys()}
        
        # Sample buses according to placement policy
        chosen_buses = self.placement_policy.sample_buses(
            n_sessions,
            self.bus_candidates,
            self.rng,
        )
        
        for bus in chosen_buses:
            # Sample site
            site = self._sample_site()
            site_counts[site] += 1
            
            # Sample session from that site
            sessions = self.ev_library.sample_sessions(
                n=1,
                sites=[site],
                rng=self.rng,
            )
            
            if sessions:
                session = sessions[0]
                spec['evs'].append({
                    "bus": int(bus),
                    "session_id": session.session_id,
                    "site": site,
                    "start_offset": self._sample_arrival_offset(horizon_steps),
                    "scale": alpha,
                    "energy_kwh": session.energy_kwh,
                    "duration_hours": session.duration_hours,
                })
        
        # Store actual site distribution
        spec['actual_site_counts'] = site_counts
        
        return spec
    
    def generate_count_growth_sweep(
        self,
        feeder_id: str,
        horizon_steps: int = 96,
        n_scenarios_per_n: int = 5,
        start_step_range: Optional[Tuple[int, int]] = None,
        verbose: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Generate scenarios sweeping N_sessions from min to max.
        
        This is the PRIMARY penetration variation mechanism.
        
        Args:
            feeder_id: Grid feeder identifier
            horizon_steps: Timesteps per scenario (96 = 24h at 15min)
            n_scenarios_per_n: Scenarios to generate at each N value
            start_step_range: (min, max) for random start step selection
            verbose: Print progress
        
        Returns:
            List of scenario specs
        """
        scenarios = []
        
        # Generate N values to test
        n_values = np.linspace(
            self.config.n_sessions_min,
            self.config.n_sessions_max,
            self.config.n_sessions_steps,
        ).astype(int)
        
        # Ensure unique values
        n_values = sorted(set(n_values))
        
        if verbose:
            print(f"Count-growth sweep: N_sessions = {n_values}")
            print(f"  Generating {n_scenarios_per_n} scenarios per N value")
        
        # Default start step range
        if start_step_range is None:
            start_step_range = (0, max(1, 35040 - horizon_steps))
        
        for n in n_values:
            for i in range(n_scenarios_per_n):
                start_step = int(self.rng.integers(start_step_range[0], start_step_range[1] + 1))
                
                spec = self.generate_scenario_spec(
                    n_sessions=int(n),
                    feeder_id=feeder_id,
                    start_step=start_step,
                    horizon_steps=horizon_steps,
                    alpha=1.0,
                )
                
                scenarios.append(spec)
            
            if verbose:
                print(f"  N={n}: generated {n_scenarios_per_n} scenarios")
        
        if verbose:
            print(f"Total scenarios: {len(scenarios)}")
        
        return scenarios
    
    def generate_from_explicit_counts(
        self,
        ev_counts: List[int],
        feeder_id: str,
        horizon_steps: int = 96,
        n_scenarios_per_count: int = 84,
        alpha_range: Tuple[float, float] = (0.9, 1.1),
        start_step_range: Optional[Tuple[int, int]] = None,
        tier_labels: Optional[Dict[int, str]] = None,
        verbose: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Generate scenarios using EXPLICIT ev_counts list for precise tier control.
        
        Unlike generate_count_growth_sweep() which uses linspace, this method
        uses your exact list of EV counts, giving you full control over the
        stress tier distribution.
        
        Recommended ev_counts for 12-tier (SAFE/NEAR/VIOLATION/INFEASIBLE × 3 levels):
            [50, 100, 200,           # SAFE-1, SAFE-2, SAFE-3
             500, 750, 1000,         # NEAR-1, NEAR-2, NEAR-3
             1500, 2000, 2500,       # VIOLATION-1, VIOLATION-2, VIOLATION-3
             4000, 6000, 10000]      # INFEASIBLE-1, INFEASIBLE-2, INFEASIBLE-3
        
        Args:
            ev_counts: Explicit list of N_sessions values (e.g., [50, 100, 200, ...])
            feeder_id: Grid feeder identifier
            horizon_steps: Timesteps per scenario (96 = 24h at 15min)
            n_scenarios_per_count: Scenarios to generate at each count value
            alpha_range: (min, max) for random alpha variation
            start_step_range: (min, max) for random start step selection
            tier_labels: Optional dict mapping count to expected tier label
            verbose: Print progress
        
        Returns:
            List of scenario specs with 'expected_tier' field if tier_labels provided
        
        Example:
            # Generate 1008 scenarios (12 counts × 84 each)
            scenarios = factory.generate_from_explicit_counts(
                ev_counts=[50, 100, 200, 500, 750, 1000, 1500, 2000, 2500, 4000, 6000, 10000],
                feeder_id="my_feeder",
                n_scenarios_per_count=84,
                tier_labels={
                    50: "SAFE-1", 100: "SAFE-2", 200: "SAFE-3",
                    500: "NEAR-1", 750: "NEAR-2", 1000: "NEAR-3",
                    1500: "VIOLATION-1", 2000: "VIOLATION-2", 2500: "VIOLATION-3",
                    4000: "INFEASIBLE-1", 6000: "INFEASIBLE-2", 10000: "INFEASIBLE-3",
                }
            )
        """
        scenarios = []
        
        if verbose:
            print(f"Generating from explicit EV counts: {ev_counts}")
            print(f"  {len(ev_counts)} count levels × {n_scenarios_per_count} scenarios = {len(ev_counts) * n_scenarios_per_count} total")
            print(f"  Alpha range: {alpha_range}")
        
        # Default start step range
        if start_step_range is None:
            start_step_range = (0, max(1, 35040 - horizon_steps))
        
        for n in ev_counts:
            for i in range(n_scenarios_per_count):
                # Random start step
                start_step = int(self.rng.integers(start_step_range[0], start_step_range[1] + 1))
                
                # Random alpha within range (for variation)
                alpha = float(self.rng.uniform(alpha_range[0], alpha_range[1]))
                
                spec = self.generate_scenario_spec(
                    n_sessions=int(n),
                    feeder_id=feeder_id,
                    start_step=start_step,
                    horizon_steps=horizon_steps,
                    alpha=alpha,
                )
                
                # Add expected tier label if provided
                if tier_labels and n in tier_labels:
                    spec['expected_tier'] = tier_labels[n]
                
                # Add count group for analysis
                spec['ev_count_group'] = int(n)
                
                scenarios.append(spec)
            
            if verbose:
                tier_info = f" (expected: {tier_labels.get(n, '?')})" if tier_labels else ""
                print(f"  N={n}: generated {n_scenarios_per_count} scenarios{tier_info}")
        
        if verbose:
            print(f"Total scenarios: {len(scenarios)}")
        
        return scenarios
    
    def generate_tiered_dataset(
        self,
        feeder_id: str,
        scenarios_per_tier: int = 250,
        horizon_steps: int = 96,
        grid_robustness: str = "robust",
        verbose: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Generate a balanced dataset with equal scenarios across SAFE/NEAR/VIOLATION/INFEASIBLE.
        
        This is a convenience method that automatically selects appropriate EV counts
        based on grid robustness and generates a balanced dataset.
        
        Args:
            feeder_id: Grid feeder identifier
            scenarios_per_tier: Scenarios per major tier (total = 4 × scenarios_per_tier)
            horizon_steps: Timesteps per scenario
            grid_robustness: "fragile", "normal", or "robust" (affects EV count ranges)
            verbose: Print progress
        
        Returns:
            List of ~1000 scenario specs balanced across tiers
        
        Grid Robustness Guide:
            - "fragile": Small rural grids (10-500 buses)
            - "normal": Medium distribution grids (500-5000 buses)
            - "robust": Large commercial grids (5000+ buses, like 1-MVLV-comm-all-0-sw)
        """
        # EV count ranges by grid robustness
        count_presets = {
            "fragile": {
                "safe": [5, 10, 20],
                "near": [30, 50, 75],
                "violation": [100, 150, 200],
                "infeasible": [300, 500, 1000],
            },
            "normal": {
                "safe": [20, 50, 100],
                "near": [150, 250, 400],
                "violation": [500, 750, 1000],
                "infeasible": [1500, 2500, 5000],
            },
            "robust": {
                "safe": [50, 100, 200],
                "near": [500, 750, 1000],
                "violation": [1500, 2000, 2500],
                "infeasible": [4000, 6000, 10000],
            },
        }
        
        presets = count_presets.get(grid_robustness, count_presets["normal"])
        
        # Build full count list with tier labels
        ev_counts = []
        tier_labels = {}
        
        for tier_name, counts in presets.items():
            for i, count in enumerate(counts, 1):
                ev_counts.append(count)
                tier_labels[count] = f"{tier_name.upper()}-{i}"
        
        # Calculate scenarios per count to reach target
        n_per_count = max(1, scenarios_per_tier // 3)  # 3 sub-levels per tier
        
        if verbose:
            print(f"Generating tiered dataset for '{grid_robustness}' grid")
            print(f"  Target: {scenarios_per_tier} scenarios per tier × 4 tiers = {scenarios_per_tier * 4} total")
        
        return self.generate_from_explicit_counts(
            ev_counts=ev_counts,
            feeder_id=feeder_id,
            horizon_steps=horizon_steps,
            n_scenarios_per_count=n_per_count,
            tier_labels=tier_labels,
            verbose=verbose,
        )
    
    def generate_alpha_bracket_sweep(
        self,
        base_spec: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """
        Generate alpha-scaled variations of a base scenario.
        
        This is for FINE-TUNING only, not primary penetration variation.
        
        Args:
            base_spec: Base scenario specification
        
        Returns:
            List of specs with different alpha values
        """
        alpha_values = np.linspace(
            self.config.alpha_min,
            self.config.alpha_max,
            self.config.alpha_bracket_steps,
        )
        
        variants = []
        for alpha in alpha_values:
            variant = base_spec.copy()
            variant['scenario_id'] = str(uuid.uuid4())
            variant['alpha'] = float(alpha)
            variant['evs'] = []
            
            for ev in base_spec['evs']:
                ev_copy = ev.copy()
                ev_copy['scale'] = float(alpha)
                variant['evs'].append(ev_copy)
            
            variants.append(variant)
        
        return variants
    
    def bracket_search_for_target_stress(
        self,
        base_spec: Dict[str, Any],
        physics_runner,
        target_stress: float,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[float], Optional[Any]]:
        """
        Binary search for alpha that achieves target stress.
        
        Args:
            base_spec: Base scenario specification
            physics_runner: PhysicsRunnerV2 instance
            target_stress: Target stress score (e.g., 0.5)
        
        Returns:
            Tuple of (best_spec, best_alpha, stress_result) or (None, None, None) if failed
        """
        alpha_lo = self.config.alpha_min
        alpha_hi = self.config.alpha_max
        
        best_spec = None
        best_alpha = None
        best_result = None
        best_diff = float('inf')
        
        for iteration in range(self.config.max_search_iterations):
            alpha = (alpha_lo + alpha_hi) / 2
            
            # Create variant with this alpha
            variant = base_spec.copy()
            variant['scenario_id'] = str(uuid.uuid4())
            variant['alpha'] = alpha
            variant['evs'] = []
            
            for ev in base_spec['evs']:
                ev_copy = ev.copy()
                ev_copy['scale'] = alpha
                variant['evs'].append(ev_copy)
            
            # Run physics and get stress
            try:
                result = physics_runner.run_scenario(variant)
                stress = result.overall_stress
                diff = abs(stress - target_stress)
                
                # Track best so far
                if diff < best_diff:
                    best_diff = diff
                    best_spec = variant
                    best_alpha = alpha
                    best_result = result
                
                # Check convergence
                if diff < self.config.search_tolerance:
                    return variant, alpha, result
                
                # Update search bounds
                if stress < target_stress:
                    alpha_lo = alpha  # Need more stress, increase alpha
                else:
                    alpha_hi = alpha  # Need less stress, decrease alpha
                    
            except Exception as e:
                # Physics failed, try lower alpha
                alpha_hi = alpha
        
        return best_spec, best_alpha, best_result
    
    def generate_stress_targeted_dataset(
        self,
        feeder_id: str,
        physics_runner,
        n_per_target: int = 20,
        horizon_steps: int = 96,
        verbose: bool = True,
    ) -> List[Tuple[Dict[str, Any], Any]]:
        """
        Generate dataset with scenarios targeting specific stress levels.
        
        Uses count-growth + alpha bracket search.
        
        Args:
            feeder_id: Grid feeder identifier
            physics_runner: PhysicsRunnerV2 instance
            n_per_target: Scenarios per target stress level
            horizon_steps: Timesteps per scenario
            verbose: Print progress
        
        Returns:
            List of (scenario_spec, stress_result) tuples
        """
        results = []
        
        for target_stress in self.config.target_stress_levels:
            if verbose:
                print(f"\nTargeting stress={target_stress:.2f}...")
            
            found = 0
            attempts = 0
            max_attempts = n_per_target * 3  # Allow some failures
            
            while found < n_per_target and attempts < max_attempts:
                attempts += 1
                
                # Generate base scenario with mid-range N
                n_sessions = self.rng.integers(
                    self.config.n_sessions_min,
                    self.config.n_sessions_max + 1,
                )
                
                start_step = int(self.rng.integers(0, max(1, 35040 - horizon_steps)))
                
                base_spec = self.generate_scenario_spec(
                    n_sessions=int(n_sessions),
                    feeder_id=feeder_id,
                    start_step=start_step,
                    horizon_steps=horizon_steps,
                )
                
                # Bracket search for target stress
                spec, alpha, result = self.bracket_search_for_target_stress(
                    base_spec,
                    physics_runner,
                    target_stress,
                )
                
                if spec is not None:
                    results.append((spec, result))
                    found += 1
                    
                    if verbose and found % 5 == 0:
                        print(f"  Found {found}/{n_per_target} for target={target_stress:.2f}")
            
            if verbose:
                print(f"  Completed: {found}/{n_per_target} scenarios for target={target_stress:.2f}")
        
        return results
    
    def generate_with_headroom_pools(
        self,
        feeder_id: str,
        net,
        baseline_results,
        n_scenarios: int = 50,
        horizon_steps: int = 96,
        valid_start_steps: Optional[List[int]] = None,
        verbose: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Generate scenarios using headroom-guided bus placement.
        
        Phase 1 Architecture Key Feature:
        - Uses HeadroomPool to categorize buses
        - Samples primarily from green/yellow pools
        - Avoids placing EVs where baseline is already stressed
        
        Args:
            feeder_id: Grid feeder ID
            net: Pandapower network with results
            baseline_results: res_bus from baseline PF
            n_scenarios: Total scenarios to generate
            horizon_steps: Timesteps per scenario
            valid_start_steps: Pre-validated start steps (from baseline gate)
            verbose: Print progress
        
        Returns:
            List of scenario specs with headroom-aware placement
        """
        # Rank buses by headroom
        rankings = rank_buses_by_headroom(
            net,
            baseline_results,
            bus_idx=self.bus_candidates,
        )
        
        # Create pools
        pools = HeadroomPool.from_rankings(rankings)
        
        if verbose:
            print(f"Headroom pools: green={len(pools.green)}, yellow={len(pools.yellow)}, red={len(pools.red)}")
        
        # Create sampling policy
        policy = SamplingPolicy.default(pools)
        
        scenarios = []
        
        for i in range(n_scenarios):
            # Pick N_sessions (count-growth)
            n_sessions = int(self.rng.integers(
                self.config.n_sessions_min,
                self.config.n_sessions_max + 1,
            ))
            
            # Pick start step from valid windows
            if valid_start_steps and len(valid_start_steps) > 0:
                start_step = int(self.rng.choice(valid_start_steps))
            else:
                start_step = int(self.rng.integers(0, max(1, 35040 - horizon_steps)))
            
            # Sample buses using headroom policy (NOT random)
            chosen_buses = policy.sample(n_sessions, self.rng)
            
            # Sample alpha from TIGHT bracket
            alpha = float(self.rng.uniform(self.config.alpha_min, self.config.alpha_max))
            
            spec = {
                "scenario_id": str(uuid.uuid4()),
                "feeder_id": feeder_id,
                "start_step": start_step,
                "horizon_steps": horizon_steps,
                "n_sessions": n_sessions,
                "alpha": alpha,
                "placement_policy": "headroom_guided",
                "evs": [],
            }
            
            # Assign sessions to buses
            for bus in chosen_buses:
                site = self._sample_site()
                
                sessions = getattr(self.ev_library, 'sample_profile_pathA', None)
                if sessions:
                    samples = sessions(n=1, rng=self.rng)
                    if samples:
                        session = samples[0]
                        spec['evs'].append({
                            "bus": int(bus),
                            "session_id": session.session_id,
                            "site": site,
                            "start_offset": self._sample_arrival_offset(horizon_steps),
                            "scale": alpha,
                            "source_path": session.source_path.value if hasattr(session, 'source_path') else "A",
                        })
                else:
                    # Fallback to legacy sampling
                    sid = self.ev_library.sample_session_id(self.rng)
                    if sid:
                        spec['evs'].append({
                            "bus": int(bus),
                            "session_id": sid,
                            "site": site,
                            "start_offset": self._sample_arrival_offset(horizon_steps),
                            "scale": alpha,
                        })
            
            scenarios.append(spec)
        
        if verbose:
            print(f"Generated {len(scenarios)} headroom-guided scenarios")
        
        return scenarios
    
    def generate_with_feedback(
        self,
        feeder_id: str,
        physics_runner,
        n_total: int = 100,
        horizon_steps: int = 96,
        valid_start_steps: Optional[List[int]] = None,
        verbose: bool = True,
    ) -> List[Tuple[Dict[str, Any], Any]]:
        """
        Generate scenarios with closed-loop feedback control.
        
        Phase 1 Architecture Section 3.3:
        - If too many violations early → reduce N or shift to green pool
        - If too many safe → increase N or shift to yellow pool
        - Never push α beyond bracket
        
        Args:
            feeder_id: Grid feeder ID
            physics_runner: PhysicsRunner instance
            n_total: Total scenarios to generate
            horizon_steps: Timesteps per scenario
            valid_start_steps: Pre-validated start steps
            verbose: Print progress
        
        Returns:
            List of (spec, result) tuples
        """
        results = []
        tier_counts = {"safe": 0, "near": 0, "violation": 0}
        
        # Adaptive parameters
        current_n_min = self.config.n_sessions_min
        current_n_max = self.config.n_sessions_max
        green_bias = 0.5  # 0=all yellow, 1=all green
        
        for i in range(n_total):
            # Feedback adjustment every 10 scenarios
            if i > 0 and i % 10 == 0 and self.config.use_feedback_control:
                total = sum(tier_counts.values())
                if total > 0:
                    violation_rate = tier_counts["violation"] / total
                    safe_rate = tier_counts["safe"] / total
                    
                    # Too many violations → reduce N and shift to green
                    if violation_rate > 0.5:
                        current_n_max = max(current_n_min + 1, current_n_max - 5)
                        green_bias = min(1.0, green_bias + 0.1)
                        if verbose:
                            print(f"  Feedback: Too many violations, reducing N_max to {current_n_max}")
                    
                    # Too many safe → increase N and shift to yellow
                    elif safe_rate > 0.5:
                        current_n_max = min(self.config.n_sessions_max + 10, current_n_max + 5)
                        green_bias = max(0.0, green_bias - 0.1)
                        if verbose:
                            print(f"  Feedback: Too many safe, increasing N_max to {current_n_max}")
            
            # Generate scenario
            n_sessions = int(self.rng.integers(current_n_min, current_n_max + 1))
            
            if valid_start_steps and len(valid_start_steps) > 0:
                start_step = int(self.rng.choice(valid_start_steps))
            else:
                start_step = int(self.rng.integers(0, max(1, 35040 - horizon_steps)))
            
            # Sample alpha from TIGHT bracket (never escalate beyond)
            alpha = float(self.rng.uniform(self.config.alpha_min, self.config.alpha_max))
            
            spec = self.generate_scenario_spec(
                n_sessions=n_sessions,
                feeder_id=feeder_id,
                start_step=start_step,
                horizon_steps=horizon_steps,
                alpha=alpha,
            )
            
            # Run physics
            try:
                result = physics_runner.run_scenario(spec)
                
                # Update tier counts
                label = result.overall_label if hasattr(result, 'overall_label') else "safe"
                if label in tier_counts:
                    tier_counts[label] += 1
                
                results.append((spec, result))
                
            except Exception as e:
                if verbose:
                    print(f"  Scenario {i} failed: {e}")
                continue
            
            if verbose and (i + 1) % 20 == 0:
                print(f"  Generated {i+1}/{n_total}: safe={tier_counts['safe']}, near={tier_counts['near']}, violation={tier_counts['violation']}")
        
        if verbose:
            print(f"\nFinal tier distribution: {tier_counts}")
        
        return results
    
    def save_scenarios(self, scenarios: List[Dict], path: str):
        """Save scenario specs to JSONL file."""
        with open(path, 'w') as f:
            for spec in scenarios:
                f.write(json.dumps(spec) + "\n")


# =============================================================================
# LEGACY GENERATORS (kept for backward compatibility)
# =============================================================================

@dataclass
class BoundarySamplingConfig:
    """Configuration for boundary-focused scenario generation."""
    
    # Alpha scaling range
    alpha_min: float = 0.5
    alpha_max: float = 3.0
    
    # Target distribution across tiers (should sum to 1.0)
    # This ensures dataset diversity
    target_distribution: Dict[str, float] = field(default_factory=lambda: {
        "safe": 0.33,
        "near": 0.34,
        "violation": 0.33,
    })
    
    # Binary search parameters
    search_tolerance: float = 0.1
    max_search_iterations: int = 10
    
    # Whether to store alpha value in scenario spec
    store_alpha: bool = True


class ScenarioGenerator:
    def __init__(self, ev_lib, bus_candidates: list):
        self.ev_lib = ev_lib
        self.bus_candidates = bus_candidates
        self.rng = np.random.default_rng(42)

    def generate_batch(self, count: int, config: dict) -> list:
        queue = []
        feeder = config.get('feeder_id', 'unknown')
        horizon = config.get('horizon_steps', 96)  # 24h
        
        # Check EV library health
        valid_sessions = getattr(self.ev_lib, 'get_valid_session_count', lambda: -1)()
        if valid_sessions == 0:
            print("WARNING: EVLibrary has no valid sessions with time-series data!")
            print("         All scenarios will have 0 EVs.")
        elif valid_sessions > 0:
            print(f"EVLibrary has {valid_sessions} valid sessions available.")
        
        total_evs_added = 0
        
        for i in range(count):
            spec = {
                "scenario_id": str(uuid.uuid4()),
                "feeder_id": feeder,
                "start_step": int(self.rng.integers(0, max(1, 35040 - horizon))),
                "horizon_steps": horizon,
                "evs": []
            }
            
            # EV Placement
            # N_evs from config or random
            n_evs = config.get('num_evs', 5)
            # Sample buses (Strategy A: Uniform)
            chosen_buses = self.rng.choice(self.bus_candidates, size=n_evs, replace=True)
            
            for b in chosen_buses:
                sid = self.ev_lib.sample_session_id(self.rng)
                if sid:
                    spec['evs'].append({
                        "bus": int(b),
                        "session_id": sid,
                        "start_offset": int(self.rng.integers(0, max(1, horizon // 2))),  # start somewhere in first half
                        "scale": 1.0
                    })
                    total_evs_added += 1
            
            queue.append(spec)
        
        avg_evs = total_evs_added / count if count > 0 else 0
        print(f"Generated {count} scenarios with {total_evs_added} total EVs ({avg_evs:.1f} avg per scenario)")
        
        return queue

    def save_queue(self, queue, path):
        with open(path, 'w') as f:
            for item in queue:
                f.write(json.dumps(item) + "\n")


class BoundaryFocusedGenerator:
    """
    Enhanced scenario generator with boundary-focused sampling.
    
    The key insight is that randomly generated scenarios tend to cluster
    in one stress regime (often all 'safe' or all 'near'). This generator
    uses alpha scaling to intentionally target boundary regions.
    
    Algorithm:
    1. Generate base scenarios with random EV placements
    2. For each base scenario, use binary search to find alpha values
       that produce each target tier (safe, near, violation)
    3. Return scenarios with appropriate alpha scaling
    
    This ensures the dataset has good coverage across all tiers.
    """
    
    def __init__(
        self,
        ev_lib,
        bus_candidates: List[int],
        physics_runner=None,  # PhysicsRunnerV2 instance for stress evaluation
        config: Optional[BoundarySamplingConfig] = None,
        seed: int = 42,
    ):
        self.ev_lib = ev_lib
        self.bus_candidates = list(bus_candidates)
        self.physics_runner = physics_runner
        self.config = config or BoundarySamplingConfig()
        self.rng = np.random.default_rng(seed)
        
        # Track tier counts for balanced sampling
        self.tier_counts = {"safe": 0, "near": 0, "violation": 0, "infeasible": 0}
    
    def _sample_session(self) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
        """
        Sample a session from the EV library, supporting both old and new APIs.
        
        Returns:
            Tuple of (session_id, session_metadata) where metadata may contain
            energy_kwh, duration_hours, site, etc. for the new API.
        """
        # New EVLibrary API: sample_sessions() returns List[EVSessionRecord]
        if hasattr(self.ev_lib, 'sample_sessions'):
            sessions = self.ev_lib.sample_sessions(n=1, rng=self.rng)
            if sessions:
                sess = sessions[0]
                return sess.session_id, {
                    'site': sess.site,
                    'energy_kwh': sess.energy_kwh,
                    'duration_hours': sess.duration_hours,
                }
            return None, None
        
        # Legacy EVLibrary API: sample_session_id() returns str
        elif hasattr(self.ev_lib, 'sample_session_id'):
            sid = self.ev_lib.sample_session_id(self.rng)
            return sid, None if sid else (None, None)
        
        return None, None

    def _generate_base_spec(self, feeder: str, horizon: int, n_evs: int) -> Dict[str, Any]:
        """Generate a base scenario specification."""
        spec = {
            "scenario_id": str(uuid.uuid4()),
            "feeder_id": feeder,
            "start_step": int(self.rng.integers(0, max(1, 35040 - horizon))),
            "horizon_steps": horizon,
            "evs": [],
            "alpha": 1.0,  # Will be modified by boundary search
        }
        
        chosen_buses = self.rng.choice(self.bus_candidates, size=n_evs, replace=True)
        
        for b in chosen_buses:
            sid, meta = self._sample_session()
            if sid:
                ev_spec = {
                    "bus": int(b),
                    "session_id": sid,
                    "start_offset": int(self.rng.integers(0, max(1, horizon // 2))),
                    "scale": 1.0,  # Base scale, will be modified by alpha
                }
                # Add metadata from new API if available
                if meta:
                    ev_spec.update(meta)
                spec['evs'].append(ev_spec)
        
        return spec
    
    def _select_target_tier(self) -> str:
        """
        Select which tier to target based on current distribution.
        
        Prioritizes under-represented tiers.
        """
        total = sum(self.tier_counts.values())
        if total == 0:
            # First scenario, random choice weighted by target
            tiers = list(self.config.target_distribution.keys())
            probs = list(self.config.target_distribution.values())
            return self.rng.choice(tiers, p=probs)
        
        # Calculate deficits
        deficits = {}
        for tier, target_frac in self.config.target_distribution.items():
            current_frac = self.tier_counts.get(tier, 0) / total
            deficits[tier] = target_frac - current_frac
        
        # Pick tier with largest deficit
        return max(deficits.keys(), key=lambda t: deficits[t])
    
    def _find_alpha_for_tier(
        self,
        spec: Dict[str, Any],
        target_tier: str,
    ) -> Tuple[float, Optional[Any]]:
        """
        Binary search for alpha that produces target tier.
        
        Returns (alpha, stress_result) or (1.0, None) if no physics runner.
        """
        if self.physics_runner is None:
            return 1.0, None
        
        alpha, result = self.physics_runner.find_boundary_alpha(
            spec=spec,
            target_tier=target_tier,
            alpha_min=self.config.alpha_min,
            alpha_max=self.config.alpha_max,
            tolerance=self.config.search_tolerance,
            max_iterations=self.config.max_search_iterations,
        )
        
        return alpha, result
    
    def generate_batch_boundary(
        self,
        count: int,
        config: dict,
        verbose: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Generate scenarios with boundary-focused sampling.
        
        Args:
            count: Number of scenarios to generate
            config: Configuration dict with feeder_id, horizon_steps, num_evs
            verbose: Print progress
        
        Returns:
            List of scenario specs with alpha values set for tier targeting
        """
        queue = []
        feeder = config.get('feeder_id', 'unknown')
        horizon = config.get('horizon_steps', 96)
        n_evs = config.get('num_evs', 5)
        
        # Reset tier counts
        self.tier_counts = {"safe": 0, "near": 0, "violation": 0, "infeasible": 0}
        
        if verbose:
            valid_sessions = getattr(self.ev_lib, 'get_valid_session_count', lambda: -1)()
            if valid_sessions > 0:
                print(f"EVLibrary has {valid_sessions} valid sessions available.")
            print(f"Generating {count} boundary-focused scenarios...")
        
        for i in range(count):
            # Generate base scenario
            spec = self._generate_base_spec(feeder, horizon, n_evs)
            
            # Select target tier
            target_tier = self._select_target_tier()
            
            # Find alpha that achieves target
            if self.physics_runner is not None:
                alpha, result = self._find_alpha_for_tier(spec, target_tier)
                
                # Apply alpha to all EV scales
                for ev in spec['evs']:
                    ev['scale'] *= alpha
                
                if self.config.store_alpha:
                    spec['alpha'] = alpha
                    spec['target_tier'] = target_tier
                
                # Track actual tier (may differ from target)
                if result is not None:
                    actual_tier = result.overall_tier
                    self.tier_counts[actual_tier] = self.tier_counts.get(actual_tier, 0) + 1
            else:
                # No physics runner - just use random alpha
                alpha = self.rng.uniform(self.config.alpha_min, self.config.alpha_max)
                for ev in spec['evs']:
                    ev['scale'] *= alpha
                spec['alpha'] = alpha
            
            queue.append(spec)
            
            if verbose and (i + 1) % 10 == 0:
                print(f"  Generated {i + 1}/{count} scenarios")
        
        if verbose:
            print(f"Tier distribution: {self.tier_counts}")
        
        return queue
    
    def generate_batch_simple(
        self,
        count: int,
        config: dict,
        alpha_strategy: str = "uniform",
    ) -> List[Dict[str, Any]]:
        """
        Generate scenarios with simple alpha strategies (no physics runner needed).
        
        Args:
            count: Number of scenarios
            config: Configuration dict
            alpha_strategy: One of:
                - "fixed": All alpha=1.0 (traditional generation)
                - "uniform": Random uniform in [alpha_min, alpha_max]
                - "linspace": Evenly spaced alphas
                - "escalating": Gradually increasing alphas
        
        Returns:
            List of scenario specs
        """
        queue = []
        feeder = config.get('feeder_id', 'unknown')
        horizon = config.get('horizon_steps', 96)
        n_evs = config.get('num_evs', 5)
        
        # Determine alpha values
        if alpha_strategy == "fixed":
            alphas = np.ones(count)
        elif alpha_strategy == "uniform":
            alphas = self.rng.uniform(self.config.alpha_min, self.config.alpha_max, count)
        elif alpha_strategy == "linspace":
            alphas = np.linspace(self.config.alpha_min, self.config.alpha_max, count)
        elif alpha_strategy == "escalating":
            # Start slow, accelerate toward higher alphas
            alphas = np.linspace(0, 1, count) ** 2 * (self.config.alpha_max - self.config.alpha_min) + self.config.alpha_min
        else:
            raise ValueError(f"Unknown alpha_strategy: {alpha_strategy}")
        
        for i, alpha in enumerate(alphas):
            spec = self._generate_base_spec(feeder, horizon, n_evs)
            
            for ev in spec['evs']:
                ev['scale'] *= alpha
            
            spec['alpha'] = float(alpha)
            queue.append(spec)
        
        return queue
    
    def save_queue(self, queue: List[Dict], path: str):
        """Save scenario queue to JSONL file."""
        with open(path, 'w') as f:
            for item in queue:
                f.write(json.dumps(item) + "\n")


# Factory function to create appropriate generator
def create_scenario_generator(
    ev_lib,
    bus_candidates: List[int],
    physics_runner=None,
    boundary_config: Optional[BoundarySamplingConfig] = None,
    use_boundary_sampling: bool = False,
    seed: int = 42,
):
    """
    Factory function to create scenario generator.
    
    Args:
        ev_lib: EV library instance
        bus_candidates: List of bus indices for EV placement
        physics_runner: PhysicsRunnerV2 instance (required for boundary sampling)
        boundary_config: BoundarySamplingConfig for boundary sampling
        use_boundary_sampling: Whether to use boundary-focused sampling
        seed: Random seed
    
    Returns:
        ScenarioGenerator or BoundaryFocusedGenerator
    """
    if use_boundary_sampling:
        return BoundaryFocusedGenerator(
            ev_lib=ev_lib,
            bus_candidates=bus_candidates,
            physics_runner=physics_runner,
            config=boundary_config,
            seed=seed,
        )
    else:
        gen = ScenarioGenerator(ev_lib, bus_candidates)
        gen.rng = np.random.default_rng(seed)
        return gen