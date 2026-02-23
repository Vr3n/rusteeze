use crate::{
    rustygrad::{Activation, Layer},
    value::Value,
};

pub struct MLP {
    pub layers: Vec<Layer>,
}

impl MLP {
    pub fn new(nin: usize, nouts: &[usize]) -> MLP {
        let mut layers = Vec::with_capacity(nouts.len());

        let mut current_nin = nin;

        for &nout in nouts {
            layers.push(Layer::new(nout, current_nin));

            current_nin = nout;
        }

        MLP { layers }
    }

    pub fn forward(&self, x: &[Value], act: Activation) -> Vec<Value> {
        let mut current_activations = x.to_vec();

        for (i, layer) in self.layers.iter().enumerate() {
            let activation = if i == self.layers.len() - 1 {
                Activation::None
            } else {
                act
            };

            current_activations = layer.forward(&current_activations, activation);
        }

        current_activations
    }

    pub fn parameters(&self) -> Vec<Value> {
        self.layers
            .iter()
            .flat_map(|layer| layer.parameters())
            .collect()
    }
}


pub struct MSE;


impl MSE {
    pub fn calculate_loss(y_preds: &[Value], y_trues: &[Value]) -> Value {
        let mut total_loss = Value::new(0.0);

        for (y_pred, y_true) in y_preds.iter().zip(y_trues.iter()) {
            let diff = y_pred - y_true;
            let squared_error = diff.pow(2.0);
            total_loss = &total_loss + &squared_error;
        }

        let n_inv = Value::new(1.0 / y_preds.len() as f64);

        &total_loss * &n_inv
    }
}
