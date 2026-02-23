use std::cell::RefCell;
use std::collections::HashSet;
use std::ops::Add;
use std::ops::Div;
use std::ops::Mul;
use std::ops::Sub;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};

static GLOBAL_VALUE_ID: AtomicUsize = AtomicUsize::new(1);

#[derive(Debug, Clone, Copy)]
pub enum Op {
    Add,
    Mul,
    Tanh,
    Relu,
    Pow(f64),
    Exp,
    None,
}

// The Internal data payload.
#[derive(Debug)]
pub struct ValueData {
    pub data: f64,
    pub grad: f64,

    pub prev: Vec<Value>,
    pub op: Op,
}

#[derive(Debug, Clone)]
pub struct Value {
    id: usize,
    inner: Rc<RefCell<ValueData>>,
}

impl Value {
    // Constructor to easily create new Values.
    pub fn new(data: f64) -> Value {
        Value {
            id: GLOBAL_VALUE_ID.fetch_add(1, Ordering::Relaxed),
            inner: Rc::new(RefCell::new(ValueData {
                data,
                grad: 0.0,
                prev: Vec::new(),
                op: Op::None,
            })),
        }
    }

    pub fn zero_grad(&self) {
        self.inner.borrow_mut().grad = 0.0;
    }

    fn calc_grad(&self) {
        let (out_grad, op, prev, out_data) = {
            let inner = self.inner.borrow();
            (inner.grad, inner.op, inner.prev.clone(), inner.data)
        };

        match op {
            Op::Add => {
                prev[0].inner.borrow_mut().grad += 1.0 * out_grad;
                prev[1].inner.borrow_mut().grad += 1.0 * out_grad;
            }
            Op::Mul => {
                let data_a = prev[0].inner.borrow().data;
                let data_b = prev[1].inner.borrow().data;

                prev[0].inner.borrow_mut().grad += data_b * out_grad;
                prev[1].inner.borrow_mut().grad += data_a * out_grad;
            }
            Op::Relu => {
                let local_grad = if out_data > 0.0 { 1.0 } else { 0.0 };
                prev[0].inner.borrow_mut().grad += local_grad * out_grad;
            }
            Op::Tanh => {
                // The current node's data IS the output of tanh
                let out_data = self.inner.borrow().data;

                // Local derivative: 1 - out^2
                let local_grad = 1.0 - (out_data * out_data);

                // Apply chain rule to the single parent
                prev[0].inner.borrow_mut().grad += local_grad * out_grad;
            }
            Op::Pow(k) => {
                let x_data = prev[0].inner.borrow().data;

                let local_grad = k * x_data.powf(k - 1.0);
                prev[0].inner.borrow_mut().grad += local_grad * out_grad;
            }
            Op::Exp => {
                let local_grad = out_data;
                prev[0].inner.borrow_mut().grad += local_grad * out_grad;
            }
            Op::None => {}
        }
    }

    pub fn data(&self) -> f64 {
        self.inner.borrow().data
    }

    pub fn grad(&self) -> f64 {
        self.inner.borrow().grad
    }

    pub fn nudge_data(&self, nudge_amount: f64) {
        self.inner.borrow_mut().data += nudge_amount
    }

    pub fn backward(&self) {
        let topo = build_topo(&self);

        self.inner.borrow_mut().grad = 1.0;

        for node in topo.iter().rev() {
            node.calc_grad();
        }
    }

    pub fn tanh(&self) -> Value {
        let x = self.inner.borrow().data;
        let out_data = x.tanh();

        Value {
            inner: Rc::new(RefCell::new(ValueData {
                data: out_data,
                grad: 0.0,
                prev: vec![self.clone()],
                op: Op::Tanh,
            })),
            id: GLOBAL_VALUE_ID.fetch_add(1, Ordering::Relaxed),
        }
    }

    pub fn relu(&self) -> Value {
        let x = self.inner.borrow().data;
        let out_data = x.max(0.0);

        Value {
            inner: Rc::new(RefCell::new(ValueData {
                data: out_data,
                grad: 0.0,
                prev: vec![self.clone()],
                op: Op::Relu,
            })),
            id: GLOBAL_VALUE_ID.fetch_add(1, Ordering::Relaxed),
        }
    }

    pub fn pow(&self, exponent: f64) -> Value {
        let x = self.inner.borrow().data;
        let out_data = x.powf(exponent);

        Value {
            inner: Rc::new(RefCell::new(ValueData {
                data: out_data,
                grad: 0.0,
                prev: vec![self.clone()],
                op: Op::Pow(exponent),
            })),
            id: GLOBAL_VALUE_ID.fetch_add(1, Ordering::Relaxed),
        }
    }

    pub fn exp(&self) -> Value {
        let x = self.inner.borrow().data;
        let out_data = x.exp();

        Value {
            inner: Rc::new(RefCell::new(ValueData {
                data: out_data,
                grad: 0.0,
                prev: vec![self.clone()],
                op: Op::Exp,
            })),
            id: GLOBAL_VALUE_ID.fetch_add(1, Ordering::Relaxed),
        }
    }
}

// Operator Overloading.
impl Add for &Value {
    type Output = Value;

    fn add(self, other: &Value) -> Value {
        let out_data = self.inner.borrow().data + other.inner.borrow().data;

        Value {
            id: GLOBAL_VALUE_ID.fetch_add(1, Ordering::Relaxed),
            inner: Rc::new(RefCell::new(ValueData {
                data: out_data,
                grad: 0.0,
                prev: vec![self.clone(), other.clone()],
                op: Op::Add,
            })),
        }
    }
}

impl Mul for &Value {
    type Output = Value;

    fn mul(self, other: &Value) -> Value {
        let out_data = self.inner.borrow().data * other.inner.borrow().data;

        Value {
            id: GLOBAL_VALUE_ID.fetch_add(1, Ordering::Relaxed),
            inner: Rc::new(RefCell::new(ValueData {
                data: out_data,
                grad: 0.0,
                prev: vec![self.clone(), other.clone()],
                op: Op::Mul,
            })),
        }
    }
}

impl Sub for &Value {
    type Output = Value;

    fn sub(self, other: &Value) -> Value {
        let minus_one = Value::new(-1.0);
        let mul = other * &minus_one;

        let result = self + &mul;

        result
    }
}

impl Div for &Value {
    type Output = Value;

    fn div(self, other: &Value) -> Value {
        let exp_val = other.pow(-1.0);

        let result = self * &exp_val;

        result
    }
}

fn dfs(node: &Value, visited: &mut HashSet<usize>, result: &mut Vec<Value>) {
    if !visited.insert(node.id) {
        return;
    }

    let prev_nodes = node.inner.borrow().prev.clone();

    for prev_node in prev_nodes {
        dfs(&prev_node, visited, result);
    }

    result.push(node.clone());
}

fn build_topo(node: &Value) -> Vec<Value> {
    let mut visited = HashSet::new();
    let mut result = Vec::new();

    dfs(node, &mut visited, &mut result);

    result
}
