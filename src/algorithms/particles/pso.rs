//! Scalar- and linear-algebra-generic particle swarm optimization.

use crate::algorithms::{gradient_free::GradientFreeStatus, stop_on_evaluation_limit};
use crate::core::{
    Callbacks, LinearAlgebra, MinimizationSummary, NalgebraProvider, RandomScalar, Vector,
};
use crate::error::{GaneshError, GaneshResult};
use crate::traits::transform::check_dimension;
use crate::traits::{
    Algorithm, CostFunction, SupportsParameterNames, Transform, TransformedProblem,
};
use fastrand::Rng;
use std::marker::PhantomData;

/// Snapshot of one linear-algebra-generic particle and its personal best.
#[derive(Clone, Debug)]
pub struct SwarmParticle<T, B>
where
    T: RandomScalar,
    B: LinearAlgebra<T>,
{
    /// Current internal-coordinate position.
    pub x: Vector<T, B>,
    /// Current velocity.
    pub velocity: Vector<T, B>,
    /// Best internal-coordinate position visited by this particle.
    pub best_x: Vector<T, B>,
    /// Objective value at `best_x`.
    pub best_fx: T,
}

struct ParticleMove<T: RandomScalar, B: LinearAlgebra<T>> {
    x: Vector<T, B>,
    velocity: Vector<T, B>,
    fx: T,
}

/// Neighborhood used for the social component of particle motion.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SwarmTopology {
    /// Every particle follows the best point found by the full swarm.
    #[default]
    Global,
    /// Each particle follows the best personal best within a circular neighborhood.
    Ring {
        /// Number of neighbors on each side of the particle.
        radius: usize,
    },
}

/// Whether particles observe a fixed or incrementally updated swarm state during a step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SwarmUpdateMethod {
    /// All particles use the personal/global bests from the start of the iteration.
    #[default]
    Synchronous,
    /// Move particles in index order and use each improvement immediately in
    /// later particles' global or ring neighborhoods.
    Asynchronous,
}

/// Initial velocity distribution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SwarmVelocityInitializer<T: RandomScalar = f64> {
    /// Start every particle at rest.
    #[default]
    Zero,
    /// Draw each component uniformly from `[-scale, scale]`.
    Uniform {
        /// Half-width of the velocity distribution.
        scale: T,
    },
}

/// Initial particle-position distribution.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum SwarmPositionInitializer<T: RandomScalar = f64> {
    /// Place one particle at the supplied initial point and draw the rest from a centered cloud.
    #[default]
    Centered,
    /// Draw every particle uniformly from the supplied external-coordinate bounds.
    Uniform {
        /// Inclusive lower and exclusive upper sampling endpoints for each parameter.
        bounds: Vec<(T, T)>,
    },
}

impl<T> SwarmPositionInitializer<T>
where
    T: RandomScalar,
{
    /// Construct a validated uniform external-coordinate initializer.
    ///
    /// # Errors
    /// Returns a configuration error for empty, non-finite, or unordered bounds.
    pub fn uniform<I>(bounds: I) -> GaneshResult<Self>
    where
        I: IntoIterator<Item = (T, T)>,
    {
        let bounds = bounds.into_iter().collect::<Vec<_>>();
        if bounds.is_empty()
            || bounds
                .iter()
                .any(|(lower, upper)| !lower.is_finite() || !upper.is_finite() || lower >= upper)
        {
            return Err(GaneshError::ConfigError(
                "uniform swarm initialization requires finite, ordered bounds".to_string(),
            ));
        }
        Ok(Self::Uniform { bounds })
    }
}

/// Configuration for linear-algebra-generic particle swarm optimization.
pub struct PSOConfig<T: RandomScalar = f64, B: LinearAlgebra<T> = NalgebraProvider> {
    /// Number of particles; zero selects `max(20, 10 * dimension)`.
    particles: usize,
    /// Velocity inertia coefficient.
    inertia: T,
    /// Cognitive attraction coefficient.
    cognitive: T,
    /// Social attraction coefficient.
    social: T,
    /// Half-width of the initial cloud in internal coordinates.
    initial_scale: T,
    /// Initial particle-position distribution.
    position_initializer: SwarmPositionInitializer<T>,
    /// Social neighborhood topology.
    topology: SwarmTopology,
    /// Timing of particle updates.
    update_method: SwarmUpdateMethod,
    /// Initial particle velocity distribution.
    velocity_initializer: SwarmVelocityInitializer<T>,
    /// Optional names for the optimized parameters.
    parameter_names: Option<Vec<String>>,
    /// Optional transform or smooth bounds.
    transform: Option<Box<dyn Transform<T, B>>>,
}

impl<T: RandomScalar, B: LinearAlgebra<T>> SupportsParameterNames for PSOConfig<T, B> {
    fn get_parameter_names_mut(&mut self) -> &mut Option<Vec<String>> {
        &mut self.parameter_names
    }
}

impl<T, B> Default for PSOConfig<T, B>
where
    T: RandomScalar,
    B: LinearAlgebra<T>,
{
    fn default() -> Self {
        Self {
            particles: 0,
            inertia: T::literal(0.8),
            cognitive: T::literal(0.1),
            social: T::literal(0.1),
            initial_scale: T::one(),
            position_initializer: SwarmPositionInitializer::default(),
            topology: SwarmTopology::default(),
            update_method: SwarmUpdateMethod::default(),
            velocity_initializer: SwarmVelocityInitializer::default(),
            parameter_names: None,
            transform: None,
        }
    }
}

impl<T, B> PSOConfig<T, B>
where
    T: RandomScalar,
    B: LinearAlgebra<T>,
{
    /// Create a configuration with the default hyperparameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the inertial weight.
    pub fn with_omega(mut self, value: T) -> GaneshResult<Self> {
        if value < T::zero() {
            return Err(GaneshError::ConfigError(
                "Inertial weight must be greater than 0".to_string(),
            ));
        }
        self.inertia = value;
        Ok(self)
    }

    /// Set the cognitive attraction weight.
    pub fn with_c1(mut self, value: T) -> GaneshResult<Self> {
        if value < T::zero() {
            return Err(GaneshError::ConfigError(
                "Cognitive weight must be greater than 0".to_string(),
            ));
        }
        self.cognitive = value;
        Ok(self)
    }

    /// Set the social attraction weight.
    pub fn with_c2(mut self, value: T) -> GaneshResult<Self> {
        if value < T::zero() {
            return Err(GaneshError::ConfigError(
                "Social weight must be greater than 0".to_string(),
            ));
        }
        self.social = value;
        Ok(self)
    }

    /// Set the particle count.
    pub fn with_particles(mut self, particles: usize) -> GaneshResult<Self> {
        if particles < 2 {
            return Err(GaneshError::ConfigError(
                "Particle count must be at least 2".to_string(),
            ));
        }
        self.particles = particles;
        Ok(self)
    }

    /// Set the half-width of centered initialization.
    pub fn with_initial_scale(mut self, scale: T) -> GaneshResult<Self> {
        if !scale.is_finite() || scale <= T::zero() {
            return Err(GaneshError::ConfigError(
                "Initial scale must be finite and greater than 0".to_string(),
            ));
        }
        self.initial_scale = scale;
        Ok(self)
    }

    /// Select the social-neighborhood topology.
    pub const fn with_topology(mut self, topology: SwarmTopology) -> Self {
        self.topology = topology;
        self
    }

    /// Select when particle updates become visible within the swarm.
    pub const fn with_update_method(mut self, update_method: SwarmUpdateMethod) -> Self {
        self.update_method = update_method;
        self
    }

    /// Select the initial velocity distribution.
    pub const fn with_velocity_initializer(
        mut self,
        velocity_initializer: SwarmVelocityInitializer<T>,
    ) -> Self {
        self.velocity_initializer = velocity_initializer;
        self
    }

    /// Convert an internal-coordinate value to external coordinates.
    pub fn to_external(&self, value: &Vector<T, B>) -> Vector<T, B> {
        self.transform
            .as_deref()
            .map_or_else(|| value.clone(), |transform| transform.to_external(value))
    }

    /// Configure a coordinate transform.
    pub fn with_transform<X>(mut self, transform: X) -> Self
    where
        X: Transform<T, B> + 'static,
    {
        self.transform = Some(Box::new(transform));
        self
    }

    /// Draw every initial particle uniformly from external-coordinate bounds.
    ///
    /// # Errors
    /// Returns a configuration error for empty, non-finite, or unordered bounds.
    pub fn with_uniform_initialization<I>(mut self, bounds: I) -> GaneshResult<Self>
    where
        I: IntoIterator<Item = (T, T)>,
    {
        self.position_initializer = SwarmPositionInitializer::uniform(bounds)?;
        Ok(self)
    }
}

/// Scalar- and linear-algebra-generic particle swarm optimizer.
///
/// When an [evaluation budget](crate::core::EvaluationBudget) interrupts a sweep, the run
/// returns the best fit from the last completed sweep with
/// [`crate::traits::StopReason::EvaluationLimit`]. The calls made during the interrupted sweep
/// still count, although the swarm and random number generator keep their state from the last
/// completed sweep.
///
/// The swarm uses finite objective scores for personal and global bests, so if the budget
/// runs out during initialization, the result includes the best finite particle evaluated
/// so far. If the swarm has yet to find a finite score, the run returns the budget error.
///
/// # References
///
/// - [Kennedy and Eberhart (1995)](https://doi.org/10.1109/ICNN.1995.488968) — The particle swarm algorithm.
/// - [Shi and Eberhart (1998)](https://doi.org/10.1109/ICEC.1998.699146) — The inertia-weight modification.
#[derive(Clone, Debug)]
pub struct PSO<T: RandomScalar = f64, B: LinearAlgebra<T> = NalgebraProvider> {
    rng: Rng,
    swarm: Vec<SwarmParticle<T, B>>,
    global_best_x: Vector<T, B>,
    global_best_fx: T,
    _provider: PhantomData<B>,
}

impl<T, B> PSO<T, B>
where
    T: RandomScalar,
    B: LinearAlgebra<T>,
{
    /// Construct with an optional deterministic seed.
    pub fn new(seed: Option<u64>) -> Self {
        Self {
            rng: seed.map_or_else(Rng::new, Rng::with_seed),
            swarm: Vec::new(),
            global_best_x: Vector::zeros(0),
            global_best_fx: T::infinity(),
            _provider: PhantomData,
        }
    }

    /// Seed this solver with one `u64` from a caller-owned RNG.
    ///
    /// The solver owns the resulting stream. See [`crate::core::rng`] for reproducibility details.
    #[cfg(feature = "rand-core")]
    pub fn from_rng(rng: &mut (impl rand_core::Rng + ?Sized)) -> Self {
        Self::new(Some(rng.next_u64()))
    }

    /// Current swarm state, suitable for tracking from an observer.
    pub fn particles(&self) -> &[SwarmParticle<T, B>] {
        &self.swarm
    }

    fn ring_best<'a>(
        &'a self,
        index: usize,
        radius: usize,
        observed_moves: &'a [ParticleMove<T, B>],
    ) -> &'a Vector<T, B> {
        let personal_best = |j: usize| {
            let particle = &self.swarm[j];
            observed_moves
                .get(j)
                .filter(|trial| trial.fx < particle.best_fx && trial.fx.is_finite())
                .map_or((&particle.best_x, particle.best_fx), |trial| {
                    (&trial.x, trial.fx)
                })
        };
        let count = self.swarm.len();
        let mut best = personal_best(index);
        for offset in 1..=radius.min(count.saturating_sub(1)) {
            for index in [
                (index + offset) % count,
                (index + count - offset % count) % count,
            ] {
                let candidate = personal_best(index);
                if candidate.1 < best.1 {
                    best = candidate;
                }
            }
        }
        best.0
    }
}

impl<T, B> Default for PSO<T, B>
where
    T: RandomScalar,
    B: LinearAlgebra<T>,
{
    fn default() -> Self {
        Self::new(Some(0))
    }
}

impl<T, B, P, U, E> Algorithm<P, GradientFreeStatus<T, B>, U, E> for PSO<T, B>
where
    T: RandomScalar,
    B: LinearAlgebra<T>,
    P: CostFunction<T, B, U, E>,
{
    type Summary = MinimizationSummary<T, B>;
    type Config = PSOConfig<T, B>;
    type Init = Vector<T, B>;

    fn initialize(
        &mut self,
        problem: &P,
        status: &mut GradientFreeStatus<T, B>,
        args: &U,
        init: &Self::Init,
        config: &Self::Config,
    ) -> Result<(), E> {
        let transformed = TransformedProblem::new(problem, config.transform.as_deref());
        let center = transformed.initial_position(init).and_then(|center| {
            if let SwarmPositionInitializer::Uniform { bounds } = &config.position_initializer {
                check_dimension("uniform swarm bounds", bounds.len(), init.len())?;
            }
            Ok(center)
        });
        let center = match center {
            Ok(center) => center,
            Err(error) => {
                status.reject_initial_geometry(init, error);
                return Ok(());
            }
        };
        let dimension = center.len();
        let count = if config.particles == 0 {
            (10 * dimension).max(20)
        } else {
            config.particles.max(2)
        };
        self.swarm.clear();
        self.global_best_fx = T::infinity();
        let mut exhausted_limit = None;
        for particle_index in 0..count {
            let x = match &config.position_initializer {
                SwarmPositionInitializer::Centered if particle_index == 0 => center.clone(),
                SwarmPositionInitializer::Centered => Vector::from_vec(
                    (0..center.len())
                        .map(|index| {
                            center.get(index)
                                + (T::literal(2.0) * T::random_unit(&mut self.rng) - T::one())
                                    * config.initial_scale
                        })
                        .collect(),
                ),
                SwarmPositionInitializer::Uniform { bounds } => {
                    let external = Vector::from_vec(
                        bounds
                            .iter()
                            .map(|(lower, upper)| {
                                *lower + (*upper - *lower) * T::random_unit(&mut self.rng)
                            })
                            .collect(),
                    );
                    let internal = transformed.to_internal(&external).and_then(|internal| {
                        check_dimension("uniform swarm point", internal.len(), dimension)?;
                        Ok(internal)
                    });
                    match internal {
                        Ok(internal) => internal,
                        Err(error) => {
                            self.swarm.clear();
                            self.global_best_x = center;
                            self.global_best_fx = T::infinity();
                            status.reject_initial_geometry(init, error);
                            return Ok(());
                        }
                    }
                }
            };
            let fx = match transformed.evaluate(&x, args) {
                Ok(fx) if fx.is_finite() => fx,
                Ok(_) => T::infinity(),
                Err(error) => {
                    let Some(limit) = problem.exhausted_evaluation_limit(&error) else {
                        return Err(error);
                    };
                    if !self.global_best_fx.is_finite() {
                        return Err(error);
                    }
                    exhausted_limit = Some(limit);
                    break;
                }
            };
            status.evals.record_f();
            if fx < self.global_best_fx {
                self.global_best_fx = fx;
                self.global_best_x = x.clone();
            }
            let velocity = match config.velocity_initializer {
                SwarmVelocityInitializer::Zero => Vector::zeros(dimension),
                SwarmVelocityInitializer::Uniform { scale } => Vector::from_vec(
                    (0..dimension)
                        .map(|_| {
                            (T::literal(2.0) * T::random_unit(&mut self.rng) - T::one()) * scale
                        })
                        .collect(),
                ),
            };
            self.swarm.push(SwarmParticle {
                velocity,
                best_x: x.clone(),
                best_fx: fx,
                x,
            });
        }
        if !self.global_best_fx.is_finite() {
            self.global_best_x = center;
            status.initialize(init.clone(), self.global_best_fx);
            return Ok(());
        }
        status.initialize(
            transformed.to_external(&self.global_best_x),
            self.global_best_fx,
        );
        if let Some(limit) = exhausted_limit {
            status.message.stop_at_evaluation_limit(limit);
        }
        Ok(())
    }

    fn step(
        &mut self,
        _current_step: usize,
        problem: &P,
        status: &mut GradientFreeStatus<T, B>,
        args: &U,
        config: &Self::Config,
    ) -> Result<(), E> {
        let transformed = TransformedProblem::new(problem, config.transform.as_deref());
        let incremental = config.update_method == SwarmUpdateMethod::Asynchronous;
        let mut rng = self.rng.clone();
        let mut moves: Vec<ParticleMove<T, B>> = Vec::with_capacity(self.swarm.len());
        let mut best_move: Option<usize> = None;
        let mut best_fx = self.global_best_fx;
        for (index, particle) in self.swarm.iter().enumerate() {
            // Read the evaluated prefix in asynchronous mode and commit the whole sweep together.
            let social_best = match config.topology {
                SwarmTopology::Global if incremental => {
                    best_move.map_or(&self.global_best_x, |best| &moves[best].x)
                }
                SwarmTopology::Global => &self.global_best_x,
                SwarmTopology::Ring { radius } => {
                    self.ring_best(index, radius, if incremental { &moves } else { &[] })
                }
            };
            let velocity = Vector::from_vec(
                (0..particle.x.len())
                    .map(|index| {
                        config.inertia * particle.velocity.get(index)
                            + config.cognitive
                                * T::random_unit(&mut rng)
                                * (particle.best_x.get(index) - particle.x.get(index))
                            + config.social
                                * T::random_unit(&mut rng)
                                * (social_best.get(index) - particle.x.get(index))
                    })
                    .collect(),
            );
            let x = particle.x.add(&velocity);
            let fx = match transformed.evaluate(&x, args) {
                Ok(fx) => fx,
                Err(error) => return stop_on_evaluation_limit(status, problem, error),
            };
            status.evals.record_f();
            if fx < best_fx && fx.is_finite() {
                best_move = Some(index);
                best_fx = fx;
            }
            moves.push(ParticleMove { x, velocity, fx });
        }
        self.rng = rng;
        if let Some(best) = best_move {
            self.global_best_x = moves[best].x.clone();
            self.global_best_fx = best_fx;
        }
        for (particle, ParticleMove { x, velocity, fx }) in self.swarm.iter_mut().zip(moves) {
            particle.x = x;
            particle.velocity = velocity;
            if fx < particle.best_fx && fx.is_finite() {
                particle.best_fx = fx;
                particle.best_x = particle.x.clone();
            }
        }
        status.set_position(
            transformed.to_external(&self.global_best_x),
            self.global_best_fx,
        );
        Ok(())
    }

    fn summarize(
        &self,
        _current_step: usize,
        _problem: &P,
        status: &GradientFreeStatus<T, B>,
        _args: &U,
        init: &Self::Init,
        config: &Self::Config,
    ) -> Result<Self::Summary, E> {
        Ok(status.to_summary(
            init,
            config.parameter_names.as_deref(),
            config.transform.as_deref(),
        ))
    }

    fn reset(&mut self) {
        self.swarm.clear();
        self.global_best_x = Vector::zeros(0);
        self.global_best_fx = T::infinity();
    }

    fn default_callbacks() -> Callbacks<Self, P, GradientFreeStatus<T, B>, U, E, Self::Config> {
        Callbacks::empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{EvalCounts, EvaluationBudget, MaxSteps};
    use crate::test_functions::Rosenbrock;
    use crate::traits::{Bounds, Objective, StopReason};
    use std::{cell::Cell, convert::Infallible};

    #[derive(Default)]
    struct FiniteOnThirdCall(Cell<usize>);

    impl CostFunction for FiniteOnThirdCall {
        fn evaluate(&self, x: &Vector, _: &()) -> Result<f64, Infallible> {
            let call = self.0.get() + 1;
            self.0.set(call);
            Ok(match call {
                2 => f64::NAN,
                3 => x.dot(x),
                _ => f64::NEG_INFINITY,
            })
        }
    }

    fn swarm_with_early_improvement() -> PSO {
        let mut swarm = PSO::new(Some(42));
        swarm.swarm = [(1.0, -1.0), (5.0, 0.0), (7.0, 0.0), (6.0, 0.0)]
            .into_iter()
            .map(|(x, velocity)| SwarmParticle {
                x: [x].into(),
                velocity: [velocity].into(),
                best_x: [x].into(),
                best_fx: x * x,
            })
            .collect();
        swarm.global_best_x = [1.0].into();
        swarm.global_best_fx = 1.0;
        swarm
    }

    fn next_social_draw(rng: &mut Rng) -> f64 {
        // PSO uses one draw for each attraction term in a one-dimensional move.
        let _cognitive = rng.f64();
        rng.f64()
    }

    #[test]
    fn asynchronous_updates_share_improvements_with_later_neighbors() {
        let mut rng = Rng::with_seed(42);
        next_social_draw(&mut rng);
        let second_draw = next_social_draw(&mut rng);
        let third_draw = next_social_draw(&mut rng);
        let problem = Objective::new(|x: &Vector, _: &()| x.dot(x));
        for topology in [SwarmTopology::Global, SwarmTopology::Ring { radius: 1 }] {
            for (update_method, second_target) in [
                (SwarmUpdateMethod::Synchronous, 1.0_f64),
                (SwarmUpdateMethod::Asynchronous, 0.0),
            ] {
                let mut swarm = swarm_with_early_improvement();
                let mut status = GradientFreeStatus::default();
                let config = PSOConfig {
                    inertia: 1.0,
                    cognitive: 0.0,
                    social: 1.0,
                    topology,
                    update_method,
                    ..PSOConfig::default()
                };
                swarm.step(0, &problem, &mut status, &(), &config).unwrap();

                let second = second_draw.mul_add(second_target - 5.0, 5.0);
                let third_target = match topology {
                    SwarmTopology::Global => second_target,
                    SwarmTopology::Ring { .. }
                        if update_method == SwarmUpdateMethod::Asynchronous =>
                    {
                        second
                    }
                    SwarmTopology::Ring { .. } => 5.0,
                };
                let third = third_draw.mul_add(third_target - 7.0, 7.0);
                assert!((swarm.particles()[1].x.get(0) - second).abs() < 1e-14);
                assert!((swarm.particles()[2].x.get(0) - third).abs() < 1e-14);
                assert_eq!(status.fx, 0.0);
                assert_eq!(status.evals, EvalCounts::new(4, 0, 0));
            }
        }
    }

    #[test]
    fn asynchronous_social_targets_skip_nonfinite_trial_scores() {
        let mut rng = Rng::with_seed(42);
        next_social_draw(&mut rng);
        let second_draw = next_social_draw(&mut rng);
        let problem = Objective::new(|x: &Vector, _: &()| {
            if x.get(0) == 0.0 {
                f64::NEG_INFINITY
            } else {
                x.dot(x)
            }
        });
        for topology in [SwarmTopology::Global, SwarmTopology::Ring { radius: 1 }] {
            let mut swarm = swarm_with_early_improvement();
            let mut status = GradientFreeStatus::default();
            let config = PSOConfig {
                inertia: 1.0,
                cognitive: 0.0,
                social: 1.0,
                topology,
                update_method: SwarmUpdateMethod::Asynchronous,
                ..PSOConfig::default()
            };
            swarm.step(0, &problem, &mut status, &(), &config).unwrap();
            let second = second_draw.mul_add(-4.0, 5.0);
            assert!((swarm.particles()[1].x.get(0) - second).abs() < 1e-14);
            assert_eq!(swarm.particles()[0].best_fx, 1.0);
        }
    }

    #[test]
    fn interrupted_sweep_preserves_the_fit_particles_and_rng() {
        let problem = Rosenbrock { n: 2 };
        let config = || PSOConfig {
            particles: 4,
            topology: SwarmTopology::Ring { radius: 1 },
            update_method: SwarmUpdateMethod::Asynchronous,
            velocity_initializer: SwarmVelocityInitializer::Uniform { scale: 0.2 },
            ..PSOConfig::default()
        };
        let mut reference = PSO::<f64>::new(Some(3));
        let accepted = reference
            .process(
                &problem,
                &(),
                [-1.2, 1.0],
                config(),
                Callbacks::empty().with_terminator(MaxSteps(1)),
            )
            .unwrap();

        let budget = EvaluationBudget::new(10);
        let mut solver = PSO::<f64>::new(Some(3));
        let fit = solver
            .process(
                &budget.value_only(&problem),
                &(),
                [-1.2, 1.0],
                config(),
                Callbacks::empty().with_terminator(MaxSteps(2)),
            )
            .unwrap();

        assert_eq!(fit.message.stop_reason(), Some(StopReason::EvaluationLimit));
        assert_eq!(fit.message.completed_steps(), Some(1));
        assert_eq!(fit.evals, EvalCounts::new(10, 0, 0));
        assert_eq!(budget.attempted(), 10);
        assert_eq!(fit.x, accepted.x);
        assert_eq!(fit.fx, accepted.fx);
        assert_eq!(solver.rng, reference.rng);
        assert_eq!(solver.global_best_x, reference.global_best_x);
        assert_eq!(solver.global_best_fx, reference.global_best_fx);
        for (particle, committed) in solver.particles().iter().zip(reference.particles()) {
            assert_eq!(particle.x, committed.x);
            assert_eq!(particle.velocity, committed.velocity);
            assert_eq!(particle.best_x, committed.best_x);
            assert_eq!(particle.best_fx, committed.best_fx);
        }
    }

    #[test]
    fn interrupted_initialization_requires_a_finite_particle_to_return_a_fit() {
        let config = || PSOConfig::default().with_particles(4).unwrap();
        let budget = EvaluationBudget::new(2);
        let result = PSO::<f64>::new(Some(3)).process(
            &budget.value_only(&FiniteOnThirdCall::default()),
            &(),
            [2.0, 4.0],
            config(),
            Callbacks::empty().with_terminator(MaxSteps(1)),
        );
        assert!(matches!(
            result,
            Err(GaneshError::EvaluationLimit { limit: 2 })
        ));
        assert_eq!(budget.attempted(), 2);

        let budget = EvaluationBudget::new(3);
        let mut solver = PSO::<f64>::new(Some(3));
        let fit = solver
            .process(
                &budget.value_only(&FiniteOnThirdCall::default()),
                &(),
                [2.0, 4.0],
                config(),
                Callbacks::empty().with_terminator(MaxSteps(1)),
            )
            .unwrap();

        assert_eq!(fit.message.stop_reason(), Some(StopReason::EvaluationLimit));
        assert_eq!(fit.message.completed_steps(), Some(0));
        assert_eq!(fit.evals, EvalCounts::new(3, 0, 0));
        assert_eq!(budget.attempted(), 3);
        assert_eq!(fit.x, solver.particles()[2].x);
        assert_eq!(fit.fx, fit.x.dot(&fit.x));
    }

    #[test]
    fn nonfinite_trial_scores_do_not_replace_a_finite_best() {
        let config = PSOConfig::default().with_particles(4).unwrap();
        let mut solver = PSO::<f64>::new(Some(3));
        let fit = solver
            .process(
                &FiniteOnThirdCall::default(),
                &(),
                [2.0, 4.0],
                config,
                Callbacks::empty().with_terminator(MaxSteps(1)),
            )
            .unwrap();

        assert_eq!(fit.message.stop_reason(), Some(StopReason::StepLimit));
        assert_eq!(fit.message.completed_steps(), Some(1));
        assert_eq!(fit.evals, EvalCounts::new(8, 0, 0));
        assert!(fit.fx.is_finite());
        assert_eq!(fit.x, solver.particles()[2].best_x);
        assert_eq!(fit.fx, fit.x.dot(&fit.x));
    }

    #[test]
    fn pso_runs_f32_with_provider_bounds() {
        let bounds = Bounds::new([(-3.0_f32, 3.0), (-3.0, 3.0)]).unwrap();
        let config = PSOConfig {
            particles: 40,
            initial_scale: 1.5,
            ..PSOConfig::<f32>::default()
        }
        .with_transform(bounds);
        let mut algorithm = PSO::<f32>::new(Some(19));
        let result = algorithm
            .process(
                &Rosenbrock { n: 2 },
                &(),
                Vector::from_vec(vec![-1.2, 1.0]),
                config,
                Callbacks::empty().with_terminator(MaxSteps(2_000)),
            )
            .unwrap();
        assert!(result.fx < 1e-3);
    }

    #[test]
    fn pso_supports_ring_async_updates_and_tracking_snapshots() {
        let config = PSOConfig {
            particles: 16,
            topology: SwarmTopology::Ring { radius: 2 },
            update_method: SwarmUpdateMethod::Asynchronous,
            velocity_initializer: SwarmVelocityInitializer::Uniform { scale: 0.2 },
            parameter_names: Some(vec!["x".to_string(), "y".to_string()]),
            ..PSOConfig::<f64>::default()
        };
        let mut algorithm = PSO::<f64>::new(Some(3));
        let mut status = GradientFreeStatus::default();
        let init = Vector::from_vec(vec![-1.2, 1.0]);
        algorithm
            .initialize(&Rosenbrock { n: 2 }, &mut status, &(), &init, &config)
            .unwrap();
        assert_eq!(algorithm.particles().len(), 16);
        assert!(algorithm
            .particles()
            .iter()
            .any(|particle| particle.velocity.norm() > 0.0));
        algorithm
            .step(0, &Rosenbrock { n: 2 }, &mut status, &(), &config)
            .unwrap();
    }

    #[test]
    fn uniform_initialization_has_a_stable_seeded_trajectory() {
        let config = PSOConfig {
            particles: 50,
            inertia: 0.8,
            cognitive: 0.1,
            social: 0.1,
            ..PSOConfig::default()
        }
        .with_uniform_initialization([(-20.0, 20.0), (-20.0, 20.0)])
        .unwrap();
        let mut algorithm = PSO::new(Some(0));
        let mut status = GradientFreeStatus::default();
        let init: Vector = [0.0, 0.0].into();
        algorithm
            .initialize(
                &crate::test_functions::Rastrigin { n: 2 },
                &mut status,
                &(),
                &init,
                &config,
            )
            .unwrap();

        algorithm
            .step(
                0,
                &crate::test_functions::Rastrigin { n: 2 },
                &mut status,
                &(),
                &config,
            )
            .unwrap();
        let first = &algorithm.particles()[0].x;
        assert!((first.get(0) - 3.671_882_090_729_494_2).abs() < 1e-12);
        assert!((first.get(1) + 17.716_181_580_514_643).abs() < 1e-12);
        assert!((status.x.get(0) + 2.903_712_090_627_188).abs() < 1e-12);
        assert!((status.x.get(1) - 4.481_572_884_539_613).abs() < 1e-12);

        algorithm
            .step(
                1,
                &crate::test_functions::Rastrigin { n: 2 },
                &mut status,
                &(),
                &config,
            )
            .unwrap();
        let first = &algorithm.particles()[0].x;
        assert!((first.get(0) - 2.721_346_020_556_052).abs() < 1e-12);
        assert!((first.get(1) + 14.314_951_044_754_629).abs() < 1e-12);
        assert!((status.x.get(0) - 3.290_704_952_357_777).abs() < 1e-12);
        assert!((status.x.get(1) + 3.801_592_895_954_696_5).abs() < 1e-12);
    }

    #[test]
    fn uniform_initialization_rejects_invalid_bounds() {
        assert!(SwarmPositionInitializer::<f64>::uniform([]).is_err());
        assert!(SwarmPositionInitializer::uniform([(1.0, 1.0)]).is_err());
        assert!(SwarmPositionInitializer::uniform([(f64::NEG_INFINITY, 1.0)]).is_err());
    }
}
