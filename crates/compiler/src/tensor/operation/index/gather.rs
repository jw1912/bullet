use crate::tensor::{DType, DValue, IRTrace, OpType, Size, TNode, TType, TValue, TensorOp, operation::CABinary};

/// Given a row-major `rows x cols` matrix and a row index per batch element,
/// produce the `batch x cols` tensor `out[b, c] = matrix[index[b], c]`.
///
/// Equivalent to `Select(broadcast(matrix))` without materialising the broadcast,
/// other than that out of range indices give a row of zeros. A col-major matrix
/// can be gathered from by first applying [`Transpose`](super::transpose::Transpose).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GatherRows {
    pub dtype: DType,
    pub batch: Size,
    pub rows: Size,
    pub cols: Size,
}

impl GatherRows {
    pub fn matrix_size(&self) -> Size {
        self.rows * self.cols
    }

    pub fn gathered_size(&self) -> Size {
        self.batch * self.cols
    }

    /// Calls `f(matrix index, gathered index)` for each gathered element with an in range row
    fn for_each(&self, indices: &TValue, mut f: impl FnMut(usize, usize)) {
        let [batch, rows, cols] = [self.batch, self.rows, self.cols].map(|x| x.get());

        let TValue::I32(indices) = indices else { panic!("Indices must be integers!") };
        assert_eq!(indices.len(), batch);

        for (b, &row) in indices.iter().enumerate() {
            if let Ok(row) = usize::try_from(row)
                && row < rows
            {
                for c in 0..cols {
                    f(cols * row + c, cols * b + c);
                }
            }
        }
    }
}

impl OpType for GatherRows {
    fn opname(&self) -> String {
        let Self { batch, rows, cols, .. } = *self;
        format!("gather.rows<{batch:?}, {rows:?}x{cols:?}>")
    }

    fn inputs(&self) -> Vec<TType> {
        vec![TType::new(self.matrix_size(), self.dtype), TType::new(self.batch, DType::I32)]
    }

    fn outputs(&self) -> Vec<TType> {
        vec![TType::new(self.gathered_size(), self.dtype)]
    }

    fn evaluate(&self, inputs: Vec<&TValue>, mut outputs: Vec<&mut TValue>) -> bool {
        assert_eq!(inputs[0].size(), self.matrix_size().get());
        assert_eq!(outputs[0].size(), self.gathered_size().get());

        for i in 0..outputs[0].size() {
            outputs[0].write(i, DValue::zero(self.dtype));
        }

        self.for_each(inputs[1], |m, g| outputs[0].write(g, inputs[0].read(m)));

        true
    }

    fn equals(&self, other: &TensorOp) -> bool {
        other.downcast::<Self>() == Some(self)
    }

    fn backward<'a>(&self, inputs: Vec<TNode<'a>>, output_grads: Vec<TNode<'a>>) -> Result<Vec<TNode<'a>>, IRTrace> {
        output_grads[0].builder().add_op([output_grads[0], inputs[1]], GatherRowsBwd(*self))
    }
}

/// Backwards pass of [`GatherRows`], given `batch x cols` values and a row index per
/// batch element, sum each batch element into its row of a row-major `rows x cols` matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GatherRowsBwd(pub GatherRows);

impl OpType for GatherRowsBwd {
    fn opname(&self) -> String {
        let GatherRows { batch, rows, cols, .. } = self.0;
        format!("gather.rows.bwd<{batch:?}, {rows:?}x{cols:?}>")
    }

    fn inputs(&self) -> Vec<TType> {
        vec![TType::new(self.0.gathered_size(), self.0.dtype), TType::new(self.0.batch, DType::I32)]
    }

    fn outputs(&self) -> Vec<TType> {
        vec![TType::new(self.0.matrix_size(), self.0.dtype)]
    }

    fn evaluate(&self, inputs: Vec<&TValue>, mut outputs: Vec<&mut TValue>) -> bool {
        assert_eq!(inputs[0].size(), self.0.gathered_size().get());
        assert_eq!(outputs[0].size(), self.0.matrix_size().get());

        for i in 0..outputs[0].size() {
            outputs[0].write(i, DValue::zero(self.0.dtype));
        }

        self.0.for_each(inputs[1], |m, g| {
            let sum = CABinary::Add.evaluate(outputs[0].read(m), inputs[0].read(g)).unwrap();
            outputs[0].write(m, sum);
        });

        true
    }

    fn equals(&self, other: &TensorOp) -> bool {
        other.downcast::<Self>() == Some(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gather() -> GatherRows {
        GatherRows { dtype: DType::I32, batch: 4.into(), rows: 2.into(), cols: 3.into() }
    }

    #[test]
    fn evaluate() {
        // [0, 1, 2]
        // [3, 4, 5]
        let matrix = TValue::I32(vec![0, 1, 2, 3, 4, 5]);
        let indices = TValue::I32(vec![1, 0, 2, -1]);
        let mut output = TValue::I32(vec![7; 12]);

        gather().evaluate(vec![&matrix, &indices], vec![&mut output]);
        assert_eq!(output, TValue::I32(vec![3, 4, 5, 0, 1, 2, 0, 0, 0, 0, 0, 0]));
    }

    #[test]
    fn evaluate_bwd() {
        let values = TValue::I32((1..=12).collect());
        let indices = TValue::I32(vec![1, 0, 1, 2]);
        let mut output = TValue::I32(vec![7; 6]);

        GatherRowsBwd(gather()).evaluate(vec![&values, &indices], vec![&mut output]);
        assert_eq!(output, TValue::I32(vec![4, 5, 6, 8, 10, 12]));
    }
}
