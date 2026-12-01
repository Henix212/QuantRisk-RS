use crate::types::*;
use crate::risk::historical_var_cvar;
use crate::utils::{
    check_confidence_level, check_equal_len_vector,
    check_positive_usize, check_weights_cov,
};
use rand::RngExt;
use rand_distr::StandardNormal;


pub fn monte_carlo_var_cvar(weights: &VecF, mu: &VecF, cov: &MatF, n_simulations: usize,confidence_level: f64) -> Result<(f64, f64)> {
    check_weights_cov(weights, cov)?;
    check_equal_len_vector(mu, weights)?;
    check_positive_usize(n_simulations as u64, "n_simulations")?;
    check_confidence_level(confidence_level)?;
    
    let l = cov.clone().cholesky().ok_or(QuantRiskError::NotSpd)?.l();
    let n = weights.len();
    let mut rng = rand::rng(); 
    let mut pnls = Vec::with_capacity(n_simulations);

    for _ in 0..n_simulations {
        let z = VecF::from_iterator(n, (0..n).map(|_| rng.sample::<f64, _>(StandardNormal)));
        let r = mu + &l * &z;
        pnls.push(weights.dot(&r));
    } 

    let pnl = VecF::from_vec(pnls);
    // n_sim > 0 and conf already validated ⇒ historical only fails on empty / bad α.
    historical_var_cvar(&pnl, confidence_level)
}