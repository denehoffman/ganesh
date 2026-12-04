use ganesh::{traits::ResidualEvaluation, Matrix, Vector};

pub struct Fixture {
    pub name: &'static str,
    pub observations: &'static [(f64, f64)],
    pub starts: [[f64; 2]; 2],
    pub parameters: [f64; 2],
    pub rss: f64,
}

pub const FIXTURES: [Fixture; 2] = [
    Fixture {
        name: "Misra1a",
        observations: &MISRA,
        starts: [[500.0, 0.0001], [250.0, 0.0005]],
        parameters: [238.94212918, 0.00055015643181],
        rss: 0.12455138894,
    },
    Fixture {
        name: "BoxBOD",
        observations: &BOX_BOD,
        starts: [[1.0, 1.0], [100.0, 0.75]],
        parameters: [213.80940889, 0.54723748542],
        rss: 1168.0088766,
    },
];

impl Fixture {
    pub fn evaluate(&self, p: &Vector, analytic: bool) -> ResidualEvaluation {
        let (a, b) = (p.get(0), p.get(1));
        let mut residuals = Vec::with_capacity(self.observations.len());
        let mut jacobian = analytic.then(|| Matrix::zeros(self.observations.len(), 2));
        for (row, &(t, y)) in self.observations.iter().enumerate() {
            let exponent = -b * t;
            let response = -exponent.exp_m1();
            residuals.push(a.mul_add(response, -y));
            if let Some(jacobian) = &mut jacobian {
                jacobian.set(row, 0, response);
                jacobian.set(row, 1, a * t * exponent.exp());
            }
        }
        ResidualEvaluation {
            residuals: residuals.into(),
            jacobian,
        }
    }
}

// Predictor and observed values from NIST StRD Misra1a and BoxBOD, respectively.
// https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/Misra1a.dat
const MISRA: [(f64, f64); 14] = [
    (77.6, 10.07),
    (114.9, 14.73),
    (141.1, 17.94),
    (190.8, 23.93),
    (239.9, 29.61),
    (289.0, 35.18),
    (332.8, 40.02),
    (378.4, 44.82),
    (434.8, 50.76),
    (477.3, 55.05),
    (536.8, 61.01),
    (593.1, 66.40),
    (689.1, 75.47),
    (760.0, 81.78),
];
// https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/BoxBOD.dat
const BOX_BOD: [(f64, f64); 6] = [
    (1.0, 109.0),
    (2.0, 149.0),
    (3.0, 149.0),
    (5.0, 191.0),
    (7.0, 213.0),
    (10.0, 224.0),
];
