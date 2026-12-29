/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.nd4j.linalg.api.ops.impl.loss;

import java.util.Arrays;
import lombok.Getter;
import lombok.NonNull;
import lombok.Setter;
import org.nd4j.autodiff.loss.LossReduce;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.loss.bp.BaseLossBp;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Collections;
import java.util.List;

public abstract class BaseLoss extends DynamicCustomOp {
    @Getter
    @Setter
    protected LossReduce lossReduce;

    public BaseLoss(@NonNull SameDiff sameDiff, @NonNull LossReduce lossReduce, @NonNull SDVariable predictions, SDVariable weights,
                    @NonNull SDVariable labels){
        super(null, sameDiff, new SDVariable[]{predictions, getWeights(sameDiff, weights, predictions), labels});
        this.lossReduce = lossReduce;
        addArgs();
    }

    public BaseLoss(@NonNull LossReduce lossReduce, @NonNull INDArray predictions, INDArray weights, @NonNull INDArray labels){
        super(new INDArray[]{predictions, getWeights(weights, predictions), labels}, null);
        this.lossReduce = lossReduce;
        addArgs();
    }

    protected static INDArray getWeights(INDArray weights, INDArray predictions) {
        return (weights != null) ? weights : Nd4j.scalar(predictions.dataType(), 1.0);
    }

    protected static SDVariable getWeights(SameDiff sd, SDVariable weights, SDVariable predictions){
        return weights != null ? weights : sd.constant(Nd4j.scalar(predictions.dataType(), 1.0));
    }

    protected BaseLoss(){ }

    protected void addArgs(){
        iArguments.clear();
        tArguments.clear();
        addIArgument(lossReduce.ordinal()); //Ops: 0 - "none"; 1 - "weighted_sum";  2 - "weighted_mean";  3 - "weighted_sum_by_nonzero_weights"
    }

    public abstract String opName();

    @Override
    public void configureFromArguments() {
        // doDiff hands lossReduce to the bp op: integer argument 0 holds it (see addArgs())
        if (!iArguments.isEmpty()) {
            this.lossReduce = LossReduce.values()[iArguments.get(0).intValue()];
        }
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes){
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() >= 2, "Expected exactly 2 or more input datatypes for %s, got %s", getClass(), inputDataTypes);
        return Collections.singletonList(inputDataTypes.get(0));    //Same as predictions
    }

    /**
     * The gradient op of this loss, with this loss' predictions and labels but the given weights.
     */
    protected BaseLossBp lossBp(SDVariable weights) {
        throw new UnsupportedOperationException("Differentiation of " + getClass().getName() + " not supported");
    }

    /**
     * True if there is one loss value per example, computed over the last (class) axis of the predictions.
     * Otherwise the shape of an unreduced loss broadcasts against the predictions.
     */
    protected boolean lossDropsClassAxis() {
        return false;
    }

    /**
     * The gradient ops return the gradients of the loss itself, summed over all its values when it is not
     * reduced. The gradient arriving from the rest of the graph is applied here.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad) {
        SDVariable upstream = grad.get(0);
        List<SDVariable> gradients = lossBp(arg(1)).outputs();
        if (lossReduce != LossReduce.NONE) {
            return Arrays.asList(
                    chain(gradients.get(0), upstream),
                    chain(gradients.get(1), upstream),
                    chain(gradients.get(2), upstream));
        }

        // One upstream value per loss value. With unit weights in the shape of the loss, the weight gradient
        // of the gradient op is the unweighted loss: exactly what each loss value contributes to dL/dweights.
        if (lossDropsClassAxis()) {
            upstream = withoutClassAxis(upstream);
        }
        BaseLossBp unitWeights = lossBp(sameDiff.onesLike(upstream));
        SDVariable unweightedLoss = unitWeights.outputs().get(1);
        SDVariable perLoss = chain(unweightedLoss, upstream);
        SDVariable atPredictions = lossDropsClassAxis() ? sameDiff.expandDims(upstream, -1) : upstream;
        return Arrays.asList(
                chain(gradients.get(0), atPredictions),
                unitWeights.reduceToWeights(unweightedLoss, arg(1), perLoss, lossDropsClassAxis()),
                chain(gradients.get(2), atPredictions));
    }

    /** The loss op returns [examples, 1] for rank 2 predictions but [a, b] for [a, b, classes]: use the latter form. */
    private SDVariable withoutClassAxis(SDVariable perExample) {
        long[] predictionsShape = arg(0).getShape();
        if (predictionsShape != null) {
            return perExample.reshape(Arrays.copyOf(predictionsShape, predictionsShape.length - 1));
        }
        return sameDiff.reshape(perExample, sameDiff.shape(arg(0).sum(false, -1)));
    }

    /** gradient * upstream, in the data type of the gradient */
    private static SDVariable chain(SDVariable gradient, SDVariable upstream) {
        return gradient.mul(upstream.dataType() == gradient.dataType() ? upstream : upstream.castTo(gradient.dataType()));
    }
}
