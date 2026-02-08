"""
Modified Four-Factor Model for SaaS Equities
==============================================
Math & Markets — SaaS Series, Part 2 Implementation

Adapts Fama-French + Momentum for recurring-revenue businesses:
  Factor 1: Efficiency Value (replaces HML)
  Factor 2: Quality Moat (replaces RMW)
  Factor 3: AI Positioning (novel, sector-specific)
  Factor 4: Adjusted Momentum (modified 12-1)

References:
  - Fama & French, "Common Risk Factors in the Returns on Stocks and Bonds" (1993)
  - Fama & French, "A Five-Factor Asset Pricing Model" (2015)
  - Gray & Vogel, "Quantitative Momentum" (2015)
  - Bessemer Venture Partners, "State of the Cloud" benchmarks
  - Bain & Company, "Will Agentic AI Disrupt SaaS?" (2025)

Usage:
  model = SaaSFactorModel()
  results = model.score(df)  # df = DataFrame with SaaS company fundamentals
  
  # Or run with built-in sample data:
  model = SaaSFactorModel()
  results = model.run_sample()

Author: K. Iyer, Math & Markets
License: MIT
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class RegimeWeights:
    """Factor weights by market regime.
    
    In distressed/panic regimes, overweight AI Positioning (the dominant 
    uncertainty) and underweight Momentum (noisy during capitulation).
    In normal regimes, equal-weight all four factors.
    """
    efficiency_value: float = 0.25
    quality_moat: float = 0.25
    ai_positioning: float = 0.25
    adjusted_momentum: float = 0.25

    @classmethod
    def normal(cls):
        return cls(0.25, 0.25, 0.25, 0.25)

    @classmethod
    def distressed(cls):
        """Current regime (SaaSpocalypse, Feb 2026)."""
        return cls(0.25, 0.30, 0.30, 0.15)

    @classmethod
    def recovery(cls):
        """Post-capitulation, momentum signals clearing up."""
        return cls(0.20, 0.25, 0.25, 0.30)


@dataclass 
class ScreenThresholds:
    """Thresholds for the quality screens applied before scoring.
    Based on Bessemer Good/Better/Best benchmarks.
    """
    # Minimum filters (companies below these are excluded)
    min_revenue_mm: float = 50.0          # $50M minimum revenue
    min_gross_margin: float = 0.60        # 60% floor
    min_revenue_growth: float = 0.0       # No negative growth (avoid melting ice cubes)
    
    # Bessemer "Good" tier benchmarks
    good_cac_payback_months: float = 18.0
    good_nrr: float = 1.00
    good_logo_retention: float = 0.85
    good_bessemer_efficiency: float = 0.5  # Net New ARR / Net Burn
    
    # Premium tier benchmarks  
    best_cac_payback_months: float = 6.0
    best_nrr: float = 1.20
    best_logo_retention: float = 0.95
    best_gross_margin: float = 0.80
    best_rule_of_40: float = 0.55


# ---------------------------------------------------------------------------
# Factor 1: Efficiency Value (replaces HML)
# ---------------------------------------------------------------------------

def compute_rule_of_40(revenue_growth: float, ebitda_margin: float) -> float:
    """Rule of 40 score = revenue growth % + EBITDA margin %.
    
    The industry standard efficiency metric. Companies above 40% are 
    considered balanced between growth and profitability.
    
    Returns raw score (e.g., 0.55 = 55%).
    """
    return revenue_growth + ebitda_margin


def compute_efficiency_value(rule_of_40_score: float, ev_revenue: float) -> float:
    """Efficiency Value = (Rule_of_40 / EV_Revenue) × 100
    
    Normalizes efficiency against what you're paying for it.
    A company at Rule of 40 = 55% trading at 5x has EV_score = 11.0.
    A company at Rule of 40 = 40% trading at 10x has EV_score = 4.0.
    The first is meaningfully cheaper per unit of efficiency.
    
    This replaces the Fama-French HML factor because book value is 
    meaningless for SaaS (R&D expensed, value in intangibles).
    """
    if ev_revenue <= 0:
        return 0.0
    return (rule_of_40_score / ev_revenue) * 100


# ---------------------------------------------------------------------------
# Factor 2: Quality Moat (replaces RMW)
# ---------------------------------------------------------------------------

def compute_quality_moat(
    gross_margin_pctl: float,
    nrr_pctl: float,
    logo_retention_pctl: float
) -> float:
    """Quality Moat = avg(GM_percentile, NRR_percentile, Retention_percentile)
    
    Composite 0-100 score ranked against the SaaS universe.
    
    Why this replaces RMW:
    - RMW (Robust Minus Weak) uses aggregate operating profitability
    - For SaaS, unit economics (GM, NRR, retention) are the real quality signal
    - NRR > 120% means the installed base doubles every ~3.8 years at zero CAC
    - That's the closest thing to a guaranteed return in software
    
    Per CFA Institute (2022): "RMW is the single factor that has consistently 
    delivered excess returns" across all time periods since 1963.
    """
    return np.mean([gross_margin_pctl, nrr_pctl, logo_retention_pctl])


def percentile_rank(series: pd.Series) -> pd.Series:
    """Rank values as percentiles (0-100) within the universe."""
    return series.rank(pct=True) * 100


# ---------------------------------------------------------------------------
# Factor 3: AI Positioning (novel sector-specific factor)
# ---------------------------------------------------------------------------

# Reference classifications for the deterministic score
AI_POSITIONING_GUIDE = """
DETERMINISTIC SCORE (0-10): How much does the product rely on precision,
state management, compliance, and audit trails?

  9-10: Financial systems of record, ERP, regulatory compliance
   7-8: Security platforms, data infrastructure, DevOps CI/CD
   5-6: Workflow automation (complex), vertical SaaS with domain rules  
   3-4: CRM, marketing automation, project management
   1-2: Content generation, basic analytics, template tools

AI INTEGRATION DEPTH (0-10): How deeply has the company embedded 
proprietary AI into its product? Not "we added a chatbot."

  9-10: AI is the product (e.g., Palantir AIP, Cursor)
   7-8: Deep workflow-level AI that increases switching costs
   5-6: Meaningful AI features enhancing core product
   3-4: Surface-level AI (copilots, summarization) 
   1-2: No real AI integration or bolt-on chatbot only

AI DISPLACEMENT RISK (0-10): Can third-party AI tools (Claude, GPT, 
Gemini) replicate the core functionality?

  9-10: Core product is trivially replicable by LLMs today
   7-8: Significant overlap with AI capabilities, weak moat
   5-6: Partial overlap, but proprietary data/workflows provide defense
   3-4: Low overlap; product requires domain-specific precision
   1-2: Negligible; AI cannot replicate deterministic state management
"""

def compute_ai_positioning(
    deterministic_score: float,
    ai_integration_depth: float,
    ai_displacement_risk: float
) -> float:
    """AI Positioning = Deterministic + AI_Integration - Displacement_Risk
    
    This is inherently qualitative — a feature, not a bug. The market is 
    mispricing precisely because it's applying a blanket discount rather 
    than doing this analytical work.
    
    Range: theoretical -10 to +20, practical range ~0 to 18.
    
    High scores: deterministic systems with deep AI integration and low 
    displacement risk (e.g., security platforms, data infrastructure).
    
    Low scores: probabilistic systems with shallow AI and high displacement 
    risk (e.g., content tools, basic analytics).
    
    Empirical support (SEG 2026): Data Infrastructure trades at 24.4x EBITDA,
    DevOps at 36.5x — both high on this scale.
    """
    return deterministic_score + ai_integration_depth - ai_displacement_risk


# ---------------------------------------------------------------------------
# Factor 4: Adjusted Momentum (modified 12-1)
# ---------------------------------------------------------------------------

def compute_adjusted_momentum(
    return_12m_ex_1m: float,
    realized_vol_30d: float,
    vol_floor: float = 0.10
) -> float:
    """Adjusted Momentum = 12_minus_1_return × (1 / realized_vol_30d)
    
    The classic momentum factor — 12-month return excluding the most recent 
    month — modified to penalize volatile drawdowns and reward steady trends.
    
    From Gray & Vogel (2015): "quality" momentum (smooth, consistent) 
    outperforms "junky" momentum (volatile, whipsaw).
    
    In capitulation environments, this helps distinguish between:
    - "The market doesn't like this" (orderly, lower vol)
    - "The market is panicking about this" (violent, high vol)
    
    A vol floor prevents division by near-zero volatility from creating 
    extreme scores during unusually calm periods.
    
    Note: momentum strategies experience severe crashes during market turns.
    J.P. Morgan Q4 2025 Factor Views flagged that momentum is "aligned with 
    expensive stocks," indicating "greater potential for a sharp momentum slide."
    Hence the reduced weight (0.15) in distressed regimes.
    """
    adj_vol = max(realized_vol_30d, vol_floor)
    return return_12m_ex_1m * (1.0 / adj_vol)


# ---------------------------------------------------------------------------
# Composite Model
# ---------------------------------------------------------------------------

class SaaSFactorModel:
    """Modified Four-Factor Model for SaaS Equities.
    
    Computes a composite SaaS_Value_Score for each company:
    
      Score = w1 × EV_score_pctl + w2 × Quality_pctl + 
              w3 × AI_Position_pctl + w4 × Momentum_pctl
    
    All factors are percentile-ranked within the universe before weighting,
    so the composite score ranges from 0 to 100.
    
    Parameters
    ----------
    weights : RegimeWeights
        Factor weights (should sum to 1.0). Use .distressed() for current 
        SaaSpocalypse conditions, .normal() for steady-state.
    thresholds : ScreenThresholds
        Minimum quality thresholds for universe inclusion.
    """

    def __init__(
        self,
        weights: Optional[RegimeWeights] = None,
        thresholds: Optional[ScreenThresholds] = None
    ):
        self.weights = weights or RegimeWeights.distressed()
        self.thresholds = thresholds or ScreenThresholds()
        
        # Validate weights sum to 1
        w_sum = (self.weights.efficiency_value + self.weights.quality_moat + 
                 self.weights.ai_positioning + self.weights.adjusted_momentum)
        assert abs(w_sum - 1.0) < 1e-6, f"Weights must sum to 1.0, got {w_sum}"

    def screen(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply minimum quality screens to filter the universe.
        
        Removes companies that fail basic quality thresholds. This follows 
        the QVM (Quality, Value, Momentum) methodology: start by excluding 
        poor quality, then layer value and momentum.
        
        Expected columns: revenue_mm, gross_margin, revenue_growth
        """
        mask = (
            (df['revenue_mm'] >= self.thresholds.min_revenue_mm) &
            (df['gross_margin'] >= self.thresholds.min_gross_margin) &
            (df['revenue_growth'] >= self.thresholds.min_revenue_growth)
        )
        screened = df[mask].copy()
        n_removed = len(df) - len(screened)
        if n_removed > 0:
            print(f"Screen removed {n_removed} companies "
                  f"({len(screened)} remaining)")
        return screened

    def compute_factors(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute raw factor scores for each company.
        
        Expected columns:
          - revenue_growth: float (e.g., 0.15 = 15%)
          - ebitda_margin: float (e.g., 0.20 = 20%)
          - ev_revenue: float (e.g., 6.0 = 6x)
          - gross_margin: float
          - nrr: float (e.g., 1.15 = 115%)
          - logo_retention: float (e.g., 0.92 = 92%)
          - deterministic_score: float (0-10)
          - ai_integration_depth: float (0-10)
          - ai_displacement_risk: float (0-10)
          - return_12m_ex_1m: float (e.g., -0.20 = -20%)
          - realized_vol_30d: float (annualized, e.g., 0.40 = 40%)
        """
        result = df.copy()

        # Factor 1: Efficiency Value
        result['rule_of_40'] = df.apply(
            lambda r: compute_rule_of_40(r['revenue_growth'], r['ebitda_margin']),
            axis=1
        )
        result['f1_efficiency_value'] = df.apply(
            lambda r: compute_efficiency_value(
                compute_rule_of_40(r['revenue_growth'], r['ebitda_margin']),
                r['ev_revenue']
            ),
            axis=1
        )

        # Factor 2: Quality Moat (percentile-rank within universe)
        gm_pctl = percentile_rank(df['gross_margin'])
        nrr_pctl = percentile_rank(df['nrr'])
        ret_pctl = percentile_rank(df['logo_retention'])
        result['f2_quality_moat'] = (gm_pctl + nrr_pctl + ret_pctl) / 3.0

        # Factor 3: AI Positioning
        result['f3_ai_positioning'] = df.apply(
            lambda r: compute_ai_positioning(
                r['deterministic_score'],
                r['ai_integration_depth'],
                r['ai_displacement_risk']
            ),
            axis=1
        )

        # Factor 4: Adjusted Momentum
        result['f4_adjusted_momentum'] = df.apply(
            lambda r: compute_adjusted_momentum(
                r['return_12m_ex_1m'],
                r['realized_vol_30d']
            ),
            axis=1
        )

        return result

    def score(self, df: pd.DataFrame, apply_screen: bool = True) -> pd.DataFrame:
        """Full pipeline: screen → compute factors → percentile rank → weight.
        
        Returns DataFrame with all factor scores and the composite 
        SaaS_Value_Score (0-100, higher = more attractive).
        """
        if apply_screen:
            df = self.screen(df)

        if len(df) < 3:
            raise ValueError(
                f"Need at least 3 companies to rank, got {len(df)}"
            )

        # Compute raw factors
        result = self.compute_factors(df)

        # Percentile-rank each factor (0-100)
        result['f1_pctl'] = percentile_rank(result['f1_efficiency_value'])
        result['f2_pctl'] = result['f2_quality_moat']  # Already percentile-based
        result['f3_pctl'] = percentile_rank(result['f3_ai_positioning'])
        result['f4_pctl'] = percentile_rank(result['f4_adjusted_momentum'])

        # Composite score
        w = self.weights
        result['saas_value_score'] = (
            w.efficiency_value * result['f1_pctl'] +
            w.quality_moat * result['f2_pctl'] +
            w.ai_positioning * result['f3_pctl'] +
            w.adjusted_momentum * result['f4_pctl']
        )

        # Classification
        result['tier'] = pd.cut(
            result['saas_value_score'],
            bins=[0, 25, 50, 75, 100],
            labels=['Avoid', 'Underweight', 'Neutral', 'Overweight'],
            include_lowest=True
        )

        # Sort by composite score descending
        result = result.sort_values('saas_value_score', ascending=False)

        return result

    def sleeve_assignment(self, scored_df: pd.DataFrame) -> dict:
        """Assign companies to strategy sleeves based on scores.
        
        Sleeve 1 (Relative Value): Long top-quartile, Short bottom-quartile
        Sleeve 2 (Profitability Factor): Companies passing Rule of 40 + FCF screen
        Sleeve 3 (Convergence): Companies below PE take-private floor
        
        Returns dict with DataFrames for each sleeve.
        """
        df = scored_df.copy()

        # Sleeve 1: Relative Value (market-neutral pair trade)
        q75 = df['saas_value_score'].quantile(0.75)
        q25 = df['saas_value_score'].quantile(0.25)
        sleeve1_long = df[df['saas_value_score'] >= q75].copy()
        sleeve1_short = df[df['saas_value_score'] <= q25].copy()

        # Sleeve 2: Profitability Factor
        sleeve2 = df[
            (df['rule_of_40'] >= 0.40) &
            (df['ebitda_margin'] >= 0.15) &  # Margin-led, not just growth
            (df['gross_margin'] >= 0.75) &
            (df['revenue_growth'] >= 0.10) &
            (df['ev_revenue'] <= df['ev_revenue'].median())
        ].copy()

        # Sleeve 3: Private-Public Convergence (take-private candidates)
        pe_floor = 4.5  # Long-run median private M&A multiple
        sleeve3 = df[
            (df['ev_revenue'] <= pe_floor) &
            (df['ebitda_margin'] >= 0.15) &
            (df['revenue_mm'] >= 100) &
            (df['revenue_mm'] <= 2000) &
            (df['nrr'] >= 1.00)
        ].copy()

        return {
            'sleeve1_long': sleeve1_long,
            'sleeve1_short': sleeve1_short,
            'sleeve2_profitability': sleeve2,
            'sleeve3_convergence': sleeve3,
        }

    def summary_report(self, scored_df: pd.DataFrame) -> str:
        """Generate a text summary of the scoring results."""
        df = scored_df
        sleeves = self.sleeve_assignment(df)

        lines = [
            "=" * 70,
            "SAAS FOUR-FACTOR MODEL — SCORING SUMMARY",
            f"Regime: {'Distressed' if self.weights.ai_positioning > 0.25 else 'Normal'}",
            f"Weights: EV={self.weights.efficiency_value:.2f} "
            f"QM={self.weights.quality_moat:.2f} "
            f"AI={self.weights.ai_positioning:.2f} "
            f"Mom={self.weights.adjusted_momentum:.2f}",
            "=" * 70,
            "",
            f"Universe: {len(df)} companies scored",
            f"Mean SaaS Value Score: {df['saas_value_score'].mean():.1f}",
            f"Median SaaS Value Score: {df['saas_value_score'].median():.1f}",
            "",
            "TOP 5 BY COMPOSITE SCORE:",
            "-" * 50,
        ]

        top5 = df.head(5)
        for _, row in top5.iterrows():
            lines.append(
                f"  {row['ticker']:>6s}  Score: {row['saas_value_score']:5.1f}  "
                f"EV/Rev: {row['ev_revenue']:4.1f}x  "
                f"R40: {row['rule_of_40']*100:4.1f}%  "
                f"NRR: {row['nrr']*100:5.1f}%  "
                f"AI Pos: {row['f3_ai_positioning']:4.1f}"
            )

        lines += [
            "",
            "BOTTOM 5 BY COMPOSITE SCORE:",
            "-" * 50,
        ]

        bottom5 = df.tail(5)
        for _, row in bottom5.iterrows():
            lines.append(
                f"  {row['ticker']:>6s}  Score: {row['saas_value_score']:5.1f}  "
                f"EV/Rev: {row['ev_revenue']:4.1f}x  "
                f"R40: {row['rule_of_40']*100:4.1f}%  "
                f"NRR: {row['nrr']*100:5.1f}%  "
                f"AI Pos: {row['f3_ai_positioning']:4.1f}"
            )

        lines += [
            "",
            "SLEEVE ASSIGNMENTS:",
            "-" * 50,
            f"  Sleeve 1 Long  (Rel. Value):   "
            f"{len(sleeves['sleeve1_long']):2d} names",
            f"  Sleeve 1 Short (Rel. Value):   "
            f"{len(sleeves['sleeve1_short']):2d} names",
            f"  Sleeve 2 (Profitability):      "
            f"{len(sleeves['sleeve2_profitability']):2d} names",
            f"  Sleeve 3 (Convergence):        "
            f"{len(sleeves['sleeve3_convergence']):2d} names",
            "",
            "=" * 70,
        ]

        return "\n".join(lines)

    def run_sample(self) -> pd.DataFrame:
        """Run the model on illustrative sample data.
        
        These are synthetic companies designed to illustrate how the model 
        differentiates across the AI disruption spectrum. Ticker symbols 
        are fictional placeholders — the point is the framework, not stock picks.
        """
        df = build_sample_data()
        scored = self.score(df)
        print(self.summary_report(scored))
        return scored


# ---------------------------------------------------------------------------
# Drawdown Protocol
# ---------------------------------------------------------------------------

@dataclass
class DrawdownProtocol:
    """Portfolio-level risk management for the multi-sleeve strategy.
    
    From Part 4: explicit escalation ladder.
    """
    current_drawdown_pct: float = 0.0
    max_saas_budget_pct: float = 0.15   # 15% of total portfolio
    vix_current: float = 20.0

    @property
    def adjusted_budget(self) -> float:
        """Adjust SaaS risk budget based on VIX and drawdown."""
        budget = self.max_saas_budget_pct
        
        # VIX override
        if self.vix_current > 30:
            budget = min(budget, 0.10)

        # Drawdown escalation
        if self.current_drawdown_pct <= -0.20:
            return 0.0    # EXIT ALL
        elif self.current_drawdown_pct <= -0.15:
            return budget * 0.50
        elif self.current_drawdown_pct <= -0.10:
            return budget * 0.75
        else:
            return budget

    @property 
    def action(self) -> str:
        if self.current_drawdown_pct <= -0.20:
            return "EXIT ALL. Reassess framework from scratch."
        elif self.current_drawdown_pct <= -0.15:
            return "Cut allocation 50%. Keep Sleeve 1 (market-neutral) only."
        elif self.current_drawdown_pct <= -0.10:
            return "Reduce allocation 25%. Tighten Sleeve 3 stop-losses."
        elif self.current_drawdown_pct <= -0.05:
            return "Review all positions against original theses. No action if intact."
        else:
            return "Within tolerance. Monitor."

    def sleeve_allocation(self) -> dict:
        """Current sleeve allocation given drawdown state."""
        budget = self.adjusted_budget
        
        if budget == 0:
            return {'sleeve1': 0, 'sleeve2': 0, 'sleeve3': 0}
        
        if self.current_drawdown_pct <= -0.15:
            # Sleeve 1 only (market-neutral)
            return {'sleeve1': budget, 'sleeve2': 0, 'sleeve3': 0}
        
        # Normal allocation: 40/35/25 split
        return {
            'sleeve1': budget * 0.40,
            'sleeve2': budget * 0.35,
            'sleeve3': budget * 0.25,
        }


# ---------------------------------------------------------------------------
# Regime Detection (simplified)
# ---------------------------------------------------------------------------

def detect_regime(
    iv_rv_ratio: float,
    rmw_factor_return_3m: float,
    igv_drawdown_from_high: float
) -> str:
    """Simplified regime detection for factor weight selection.
    
    Uses three signals:
    1. IV/RV ratio: implied vs realized vol. >1.5 = market pricing more risk 
       than realized (favors mean-reversion). <0.8 = underpricing risk.
    2. RMW factor momentum: trailing 3-month return of the profitability 
       factor within SaaS universe. Positive = profitability factor in regime.
    3. IGV drawdown: >15% from 52-week high = sector stress.
    
    Returns: 'distressed', 'normal', or 'recovery'
    """
    if igv_drawdown_from_high < -0.15 and iv_rv_ratio > 1.3:
        return 'distressed'
    elif rmw_factor_return_3m > 0.05 and iv_rv_ratio < 1.2:
        return 'recovery'
    else:
        return 'normal'


def get_regime_weights(regime: str) -> RegimeWeights:
    """Map regime to factor weights."""
    mapping = {
        'distressed': RegimeWeights.distressed(),
        'normal': RegimeWeights.normal(),
        'recovery': RegimeWeights.recovery(),
    }
    return mapping.get(regime, RegimeWeights.normal())


# ---------------------------------------------------------------------------
# Position Sizing (Kelly-inspired for Sleeve 3)
# ---------------------------------------------------------------------------

def kelly_position_size(
    prob_event: float,
    expected_premium: float,
    cost_of_carry: float,
    realized_vol: float,
    max_position: float = 0.05
) -> float:
    """Kelly-inspired position sizing for event-driven (Sleeve 3) positions.
    
    size = (p × premium - (1-p) × cost_of_carry) / variance
    
    Capped at max_position to prevent over-concentration.
    
    Parameters
    ----------
    prob_event : float
        Estimated probability of take-private within 18 months (0-1)
    expected_premium : float  
        Expected take-private premium (e.g., 0.35 = 35%)
    cost_of_carry : float
        Opportunity cost of capital (e.g., 0.05 = 5% annual)
    realized_vol : float
        Stock's annualized realized volatility
    max_position : float
        Maximum position size as fraction of sleeve capital
    """
    if realized_vol <= 0:
        return 0.0
    
    edge = prob_event * expected_premium - (1 - prob_event) * cost_of_carry
    variance = realized_vol ** 2
    
    raw_size = max(0, edge / variance)
    
    # Half-Kelly for conservatism (standard practice)
    return min(raw_size * 0.5, max_position)


# ---------------------------------------------------------------------------
# Sample Data (illustrative — not real companies)
# ---------------------------------------------------------------------------

def build_sample_data() -> pd.DataFrame:
    """Build illustrative sample data spanning the AI disruption spectrum.
    
    These are synthetic companies designed to show how the model differentiates.
    Names are fictional. The point is the framework, not stock picks.
    
    Categories represented:
    - Deterministic systems of record (high AI positioning)
    - AI-native platforms (gold mines)
    - Mixed-exposure workflow tools (open doors)
    - Probabilistic content/analytics tools (battlegrounds)
    """
    data = {
        'ticker': [
            'DETR',    # Deterministic ERP / compliance platform
            'SCUR',    # Security / data infrastructure
            'FNSYS',   # Financial systems of record
            'DEVP',    # DevOps platform with deep AI
            'VRTL',    # Vertical SaaS (healthcare)
            'WKFL',    # Workflow automation (complex)
            'CRMX',    # CRM / sales automation
            'MKTG',    # Marketing automation
            'PMGT',    # Project management
            'ANLZ',    # Basic analytics platform
            'CNTX',    # Content generation tool
            'TMPL',    # Template / design tool
            'RPTG',    # Reporting / BI tool
            'HRDX',    # HR / people analytics
            'COLB',    # Collaboration / docs
        ],
        'name': [
            'DetermaCorp',
            'SecureBase',
            'FinRecordSys',
            'DevPlatform AI',
            'HealthVertical',
            'WorkflowPro',
            'SalesCRM Plus',
            'MarketAutomate',
            'ProjManage Co',
            'AnalyticBasic',
            'ContentGenAI',
            'TemplateDesign',
            'ReportBuilder',
            'PeopleMetrics',
            'CollabDocs',
        ],
        'revenue_mm': [
            800, 1200, 500, 350, 200,
            600, 900, 400, 300, 250,
            150, 180, 220, 280, 450,
        ],
        'revenue_growth': [
            0.14, 0.22, 0.11, 0.35, 0.28,
            0.16, 0.12, 0.18, 0.10, 0.08,
            0.30, 0.15, 0.06, 0.13, 0.09,
        ],
        'ebitda_margin': [
            0.28, 0.22, 0.32, 0.10, 0.08,
            0.25, 0.20, 0.12, 0.22, 0.18,
            -0.05, 0.10, 0.24, 0.15, 0.16,
        ],
        'ev_revenue': [
            6.5, 10.0, 5.0, 14.0, 8.0,
            5.5, 4.0, 5.5, 3.5, 3.0,
            7.0, 3.8, 2.8, 4.2, 3.2,
        ],
        'gross_margin': [
            0.82, 0.78, 0.85, 0.75, 0.72,
            0.80, 0.76, 0.74, 0.78, 0.70,
            0.68, 0.72, 0.80, 0.73, 0.77,
        ],
        'nrr': [
            1.15, 1.25, 1.12, 1.35, 1.22,
            1.14, 1.08, 1.10, 1.05, 1.02,
            1.18, 1.04, 0.98, 1.06, 1.01,
        ],
        'logo_retention': [
            0.95, 0.93, 0.96, 0.90, 0.88,
            0.94, 0.91, 0.87, 0.92, 0.88,
            0.82, 0.85, 0.90, 0.89, 0.86,
        ],
        # AI Positioning scores (qualitative, 0-10 each)
        'deterministic_score': [
            9, 8, 10, 6, 7,
            6, 4, 3, 3, 2,
            1, 2, 3, 3, 2,
        ],
        'ai_integration_depth': [
            6, 8, 5, 9, 6,
            5, 4, 4, 3, 2,
            7, 3, 2, 3, 3,
        ],
        'ai_displacement_risk': [
            1, 2, 1, 2, 3,
            4, 5, 6, 6, 7,
            8, 8, 7, 6, 7,
        ],
        # Market data
        'return_12m_ex_1m': [
            -0.12, 0.05, -0.08, 0.15, -0.05,
            -0.18, -0.25, -0.22, -0.30, -0.35,
            -0.10, -0.40, -0.32, -0.20, -0.28,
        ],
        'realized_vol_30d': [
            0.30, 0.35, 0.28, 0.45, 0.38,
            0.32, 0.38, 0.40, 0.35, 0.42,
            0.55, 0.48, 0.40, 0.36, 0.42,
        ],
    }

    return pd.DataFrame(data)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == '__main__':

    print("\n" + "=" * 70)
    print("MODIFIED FOUR-FACTOR MODEL FOR SaaS EQUITIES")
    print("Math & Markets — SaaS Series Implementation")
    print("=" * 70 + "\n")

    # --- 1. Detect regime ---
    regime = detect_regime(
        iv_rv_ratio=1.6,             # Elevated: market pricing more risk
        rmw_factor_return_3m=-0.02,  # Profitability factor slightly negative
        igv_drawdown_from_high=-0.28 # IGV down 28% from 52-week high
    )
    print(f"Detected regime: {regime.upper()}")
    weights = get_regime_weights(regime)
    print(f"Factor weights: EV={weights.efficiency_value:.2f}, "
          f"QM={weights.quality_moat:.2f}, "
          f"AI={weights.ai_positioning:.2f}, "
          f"Mom={weights.adjusted_momentum:.2f}\n")

    # --- 2. Run the model ---
    model = SaaSFactorModel(weights=weights)
    df = build_sample_data()
    scored = model.score(df)
    print(model.summary_report(scored))

    # --- 3. Factor detail for top and bottom names ---
    print("\nFACTOR DETAIL — TOP 3:")
    print("-" * 70)
    cols = ['ticker', 'f1_efficiency_value', 'f2_quality_moat', 
            'f3_ai_positioning', 'f4_adjusted_momentum', 'saas_value_score']
    print(scored[cols].head(3).to_string(index=False))

    print("\nFACTOR DETAIL — BOTTOM 3:")
    print("-" * 70)
    print(scored[cols].tail(3).to_string(index=False))

    # --- 4. Sleeve assignments ---
    sleeves = model.sleeve_assignment(scored)
    print("\n\nSLEEVE 1 — LONG (Relative Value):")
    if len(sleeves['sleeve1_long']) > 0:
        print(sleeves['sleeve1_long'][['ticker', 'saas_value_score', 
              'ev_revenue', 'f3_ai_positioning']].to_string(index=False))
    
    print("\nSLEEVE 1 — SHORT (Relative Value):")
    if len(sleeves['sleeve1_short']) > 0:
        print(sleeves['sleeve1_short'][['ticker', 'saas_value_score', 
              'ev_revenue', 'f3_ai_positioning']].to_string(index=False))

    print("\nSLEEVE 3 — CONVERGENCE CANDIDATES:")
    if len(sleeves['sleeve3_convergence']) > 0:
        s3 = sleeves['sleeve3_convergence']
        for _, row in s3.iterrows():
            size = kelly_position_size(
                prob_event=0.20,
                expected_premium=0.35,
                cost_of_carry=0.05,
                realized_vol=row['realized_vol_30d']
            )
            print(f"  {row['ticker']:>6s}  EV/Rev: {row['ev_revenue']:.1f}x  "
                  f"Kelly size: {size*100:.1f}%")
    else:
        print("  No candidates pass all Sleeve 3 filters.")

    # --- 5. Drawdown protocol check ---
    print("\n\nDRAWDOWN PROTOCOL CHECK:")
    print("-" * 70)
    protocol = DrawdownProtocol(
        current_drawdown_pct=-0.08,
        max_saas_budget_pct=0.15,
        vix_current=28
    )
    print(f"  Current drawdown: {protocol.current_drawdown_pct*100:.0f}%")
    print(f"  VIX: {protocol.vix_current:.0f}")
    print(f"  Adjusted budget: {protocol.adjusted_budget*100:.1f}% of portfolio")
    print(f"  Action: {protocol.action}")
    alloc = protocol.sleeve_allocation()
    print(f"  Sleeve allocation: S1={alloc['sleeve1']*100:.1f}%, "
          f"S2={alloc['sleeve2']*100:.1f}%, "
          f"S3={alloc['sleeve3']*100:.1f}%")

    print("\n" + "=" * 70)
    print("NOTE: Sample data is illustrative. Replace with real fundamentals")
    print("from Capital IQ, Bloomberg, or equivalent for live use.")
    print("AI Positioning scores require qualitative judgment — see docstring.")
    print("=" * 70 + "\n")
