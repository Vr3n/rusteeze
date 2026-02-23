use crate::value::Value;

pub struct SGD {
    params: Vec<Value>,
    lr: f64,
}

impl SGD {
    pub fn new(params: Vec<Value>, lr: f64) -> SGD {
        SGD { params, lr }
    }

    pub fn zero_grad(&self) {
        for p in &self.params {
            p.zero_grad();
        }
    }

    pub fn step(&self) {
        for p in &self.params {
            let grad = p.grad();

            p.nudge_data(-self.lr * grad);
        }
    }
}
