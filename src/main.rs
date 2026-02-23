mod models;
mod optim;
mod rustygrad;
mod value;

use crate::{models::{MLP, MSE}, optim::SGD, rustygrad::Activation, value::Value};

fn main() {
    let model = MLP::new(3, &[4, 2, 1]);

    let xs = vec![
        vec![Value::new(2.0), Value::new(3.0), Value::new(-1.0)],
        vec![Value::new(3.0), Value::new(-1.0), Value::new(0.5)],
        vec![Value::new(0.5), Value::new(1.0), Value::new(1.0)],
        vec![Value::new(1.0), Value::new(1.0), Value::new(-1.0)],
    ];

    let ys = [
        Value::new(1.0),
        Value::new(-1.0),
        Value::new(-1.0),
        Value::new(1.0),
    ];

    let learning_rate = 0.05;
    let epochs = 300;

    let optimizer = SGD::new(model.parameters(), learning_rate);

    for epoch in 0..epochs {
        let mut ypreds = Vec::new();

        for x in &xs {
            ypreds.push(model.forward(x, Activation::Tanh)[0].clone());
        }

        let loss = MSE::calculate_loss(&ypreds, &ys);

        optimizer.zero_grad();
        loss.backward();
        optimizer.step();

        if epoch % 5 == 0 {
            println!("Epoch {}: Loss = {:.4}", epoch, loss.data());
        }
    }

    println!("Total network parameters: {}", model.parameters().len());
}
