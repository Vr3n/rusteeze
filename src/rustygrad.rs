use crate::value::Value;
use rand::RngExt;

#[derive(Debug, Clone)]
pub struct Neuron {
    weights: Vec<Value>,
    bias: Value,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Copy)]
pub enum Activation {
    Tanh,
    ReLu,
    None,
}

impl Neuron {
    pub fn new(nin: usize) -> Neuron {
        let mut rng = rand::rng();

        let mut weights = Vec::with_capacity(nin);

        for _ in 0..nin {
            weights.push(Value::new(rng.random_range(-0.1..0.1)));
        }

        let bias = Value::new(rng.random_range(-0.1..0.1));

        Neuron { weights, bias }
    }

    pub fn forward(&self, x: &[Value]) -> Value {
        assert_eq!(
            self.weights.len(),
            x.len(),
            "Input length must match neuron weight lengt."
        );

        let mut sum = self.bias.clone();

        for (w, x_in) in self.weights.iter().zip(x.iter()) {
            let wx = w * x_in;
            sum = &sum + &wx;
        }

        sum
    }

    pub fn parameters(&self) -> Vec<Value> {
        let mut params = self.weights.clone();

        params.push(self.bias.clone());

        params
    }
}

#[derive(Debug, Clone)]
pub struct Layer {
    neurons: Vec<Neuron>,
}

impl Layer {
    pub fn new(num_neurons: usize, nins: usize) -> Layer {
        let mut neurons = Vec::with_capacity(num_neurons);

        for _ in 0..num_neurons {
            neurons.push(Neuron::new(nins));
        }

        Layer { neurons }
    }

    fn activate(x: &Value, activation: Activation) -> Value {
        match activation {
            Activation::Tanh => return x.tanh(),
            Activation::ReLu => return x.relu(),
            Activation::None => return x.clone(),
        }
    }

    pub fn forward(&self, x: &[Value], activation: Activation) -> Vec<Value> {
        self.neurons
            .iter()
            .map(|neuron| Self::activate(&neuron.forward(x), activation))
            .collect()
    }

    pub fn parameters(&self) -> Vec<Value> {
        self.neurons
            .iter()
            .flat_map(|neuron| neuron.parameters())
            .collect()
    }
}
