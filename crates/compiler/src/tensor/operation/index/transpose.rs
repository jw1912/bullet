use crate::tensor::{DType, IRTrace, OpType, Size, TNode, TType, TValue, TensorOp};

/// Copy a col-major `rows x cols` matrix into a row-major one.
///
/// The output is laid out the same as a col-major `cols x rows` matrix,
/// so transposing that again gives back the original.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Transpose {
    pub dtype: DType,
    pub rows: Size,
    pub cols: Size,
}

impl OpType for Transpose {
    fn opname(&self) -> String {
        format!("transpose<{:?}x{:?}>", self.rows, self.cols)
    }

    fn inputs(&self) -> Vec<TType> {
        vec![TType::new(self.rows * self.cols, self.dtype)]
    }

    fn outputs(&self) -> Vec<TType> {
        self.inputs()
    }

    fn evaluate(&self, inputs: Vec<&TValue>, mut outputs: Vec<&mut TValue>) -> bool {
        let [rows, cols] = [self.rows, self.cols].map(|x| x.get());

        for r in 0..rows {
            for c in 0..cols {
                outputs[0].write(cols * r + c, inputs[0].read(rows * c + r));
            }
        }

        true
    }

    fn equals(&self, other: &TensorOp) -> bool {
        other.downcast::<Self>() == Some(self)
    }

    fn backward<'a>(&self, _: Vec<TNode<'a>>, output_grads: Vec<TNode<'a>>) -> Result<Vec<TNode<'a>>, IRTrace> {
        let inverse = Transpose { dtype: self.dtype, rows: self.cols, cols: self.rows };
        output_grads[0].builder().add_op([output_grads[0]], inverse)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn transpose() -> Transpose {
        Transpose { dtype: DType::I32, rows: 2.into(), cols: 3.into() }
    }

    #[test]
    fn evaluate() {
        // [0, 2, 4]
        // [1, 3, 5]
        let matrix = TValue::I32(vec![0, 1, 2, 3, 4, 5]);
        let mut output = TValue::I32(vec![7; 6]);

        transpose().evaluate(vec![&matrix], vec![&mut output]);
        assert_eq!(output, TValue::I32(vec![0, 2, 4, 1, 3, 5]));
    }

    #[test]
    fn inverse() {
        let matrix = TValue::I32((0..6).collect());
        let mut transposed = TValue::I32(vec![7; 6]);
        let mut output = TValue::I32(vec![7; 6]);

        transpose().evaluate(vec![&matrix], vec![&mut transposed]);
        Transpose { dtype: DType::I32, rows: 3.into(), cols: 2.into() }.evaluate(vec![&transposed], vec![&mut output]);
        assert_eq!(output, matrix);
    }
}
