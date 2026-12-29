/*
 *  ******************************************************************************
 *  *
 *  * Licensed under the Apache License, Version 2.0 (the "License");
 *  * you may not use this file except in compliance with the License.
 *  * You may obtain a copy of the License at
 *  *
 *  *     http://www.apache.org/licenses/LICENSE-2.0
 *  *
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS,
 *  * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *  * See the License for the specific language governing permissions and
 *  * limitations under the License.
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.frameworks.samediff;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.validation.GradCheckUtil;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.loss.*;
import org.nd4j.linalg.api.ops.impl.loss.bp.FeatureDistillationLossBp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.Arrays;
import java.util.Collections;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Loss ops used in the middle of a graph: whatever is applied to a loss afterwards (a mask, a scale,
 * a weighted sum of several losses) must reach the gradients of its inputs. Every case is checked
 * against finite differences.
 */
public class LossGradientChainRuleTest extends BaseNd4jTestWithBackends {

    private static final String[] UNWEIGHTED_LOSSES = {"sparseSoftmax", "sparseSoftmaxRank3", "softmaxWithLogits",
            "softmaxWithLogitsLastAxis", "softmaxWithLogitsAxis0", "l2", "contrastive", "attentionDistillation",
            "featureDistillation", "featureDistillationProjected"};

    private DataType initialDataType;

    @BeforeEach
    public void before() {
        initialDataType = Nd4j.dataType();
        Nd4j.setDataType(DataType.DOUBLE);
    }

    @AfterEach
    public void after() {
        Nd4j.setDataType(initialDataType);
    }

    @ParameterizedTest(name = "{1}")
    @MethodSource("unweightedCases")
    public void testUnweightedLossInsideGraph(Nd4jBackend backend, String loss) {
        SameDiff sd = SameDiff.create();
        useInsideGraph(unweightedLoss(sd, loss));
        assertGradients(sd, loss);
    }

    @ParameterizedTest
    @MethodSource("configs")
    public void testCtcLossInsideGraph(Nd4jBackend backend) {
        SameDiff sd = SameDiff.create();
        SDVariable logits = sd.var("logits", sequence(-1.3, 0.37, 2, 4, 4));
        SDVariable loss = new CtcLoss(sd, sd.constant("targets", Nd4j.createFromArray(new int[]{1, 2, 3, 1}).reshape(2, 2)),
                sd.nn.logSoftmax(logits, 2), sd.constant("targetLengths", Nd4j.createFromArray(new int[]{2, 1})),
                sd.constant("logitLengths", Nd4j.createFromArray(new int[]{4, 3})), 0).outputVariable();
        useInsideGraph(loss);
        assertGradients(sd, "ctc");
    }

    /** All three gradients of the projected feature loss, differentiated once more. */
    @ParameterizedTest
    @MethodSource("configs")
    public void testProjectedFeatureLossSecondOrder(Nd4jBackend backend) {
        SameDiff sd = SameDiff.create();
        SDVariable[] gradients = new FeatureDistillationLossBp(sd, sd.var("student", sequence(-0.8, 0.37, 3, 4)),
                sd.var("teacher", sequence(0.9, -0.23, 3, 2)), sd.var("projection", sequence(-0.4, 0.13, 4, 2))).outputVariables();
        assertEquals(3, gradients.length);
        onlyLoss(gradients[0].mul(sd.constant(sequence(0.3, -0.11, 3, 4))).sum()
                .add(gradients[1].mul(sd.constant(sequence(-0.6, 0.29, 3, 2))).sum())
                .add(gradients[2].mul(sd.constant(sequence(0.8, -0.17, 4, 2))).sum()));
        assertGradients(sd, "projected feature loss, second order");
    }

    /** The case that exposed the bug: masked per-token losses, where padding must not be trained. */
    @ParameterizedTest
    @MethodSource("configs")
    public void testMaskedTokensGetNoGradient(Nd4jBackend backend) {
        SameDiff sd = SameDiff.create();
        SDVariable logits = sd.var("logits", sequence(-0.8, 0.37, 4, 3));
        SDVariable mask = sd.constant("mask", Nd4j.createFromArray(new double[]{1, 1, 0, 0}));
        SDVariable perToken = sd.loss.sparseSoftmaxCrossEntropy(logits,
                sd.constant("labels", Nd4j.createFromArray(new int[]{0, 2, 1, 0})));
        onlyLoss(perToken.mul(mask).sum().div(mask.sum()));

        INDArray gradient = sd.calculateGradients(Collections.emptyMap(), "logits").get("logits");
        INDArray softmax = Nd4j.nn().softmax(logits.getArr(), 1);
        for (int token = 0; token < 4; token++) {
            for (int k = 0; k < 3; k++) {
                double target = (token == 0 && k == 0) || (token == 1 && k == 2) ? 1 : 0;
                double expected = token < 2 ? (softmax.getDouble(token, k) - target) / 2 : 0;
                assertEquals(expected, gradient.getDouble(token, k), 1e-10, "token " + token + " class " + k);
            }
        }
    }

    /** Uneven factors per element plus a non-linear step, so that a lost upstream gradient cannot cancel out. */
    private static void useInsideGraph(SDVariable loss) {
        long[] shape = loss.eval().shape();
        SDVariable factors = loss.getSameDiff().constant("factors", shape.length == 0
                ? Nd4j.scalar(-1.7) : sequence(-0.7, 0.45, shape));
        SDVariable scaled = loss.mul(factors);
        onlyLoss(scaled.add(scaled.mul(scaled).mul(0.05)).sum());
    }

    /** sd.loss methods mark their own result as a loss; replace that, or both would be trained. */
    private static void onlyLoss(SDVariable loss) {
        loss.getSameDiff().setLossVariables(loss.name());
    }

    private static void assertGradients(SameDiff sd, String caseName) {
        assertTrue(GradCheckUtil.checkGradients(sd, null), "Gradient check failed for " + caseName);
    }

    private static SDVariable unweightedLoss(SameDiff sd, String loss) {
        SDVariable x = sd.var("x", sequence(-0.8, 0.37, 3, 4));
        switch (loss) {
            case "sparseSoftmax":
                return sd.loss.sparseSoftmaxCrossEntropy(x, sd.constant("y", Nd4j.createFromArray(new int[]{0, 3, 1})));
            case "sparseSoftmaxRank3":
                return sd.loss.sparseSoftmaxCrossEntropy(sd.var("x3", sequence(-0.8, 0.37, 2, 3, 4)),
                        sd.constant("y", Nd4j.createFromArray(new int[]{0, 3, 1, 2, 2, 0}).reshape(2, 3)));
            case "softmaxWithLogits": return softmaxWithLogits(sd, x, 1);
            case "softmaxWithLogitsLastAxis": return softmaxWithLogits(sd, x, -1);
            case "softmaxWithLogitsAxis0": return softmaxWithLogits(sd, x, 0);
            case "l2": return new L2Loss(sd, x).outputVariable();
            case "contrastive":
                return new ContrastiveLoss(sd, x, sd.var("y", sequence(0.9, -0.23, 3, 4)), 0.7).outputVariable();
            case "attentionDistillation":
                return new AttentionDistillationLoss(sd, sd.var("student", sequence(0.1, 0.07, 1, 2, 3, 3)),
                        sd.var("teacher", sequence(0.9, -0.05, 1, 2, 3, 3))).outputVariable();
            case "featureDistillation":
                return new FeatureDistillationLoss(sd, x, sd.var("teacher", sequence(0.9, -0.23, 3, 4))).outputVariable();
            case "featureDistillationProjected":
                return new FeatureDistillationLoss(sd, x, sd.var("teacher", sequence(0.9, -0.23, 3, 2)),
                        sd.var("projection", sequence(-0.4, 0.13, 4, 2))).outputVariable();
            default: throw new IllegalArgumentException(loss);
        }
    }

    private static SDVariable softmaxWithLogits(SameDiff sd, SDVariable x, int axis) {
        return new SoftmaxCrossEntropyWithLogitsLoss(sd, x, sd.var("y", sequence(0.05, 0.03, 3, 4)), axis).outputVariable();
    }

    private static INDArray sequence(double start, double step, long... shape) {
        int n = (int) Arrays.stream(shape).reduce(1, (a, b) -> a * b);
        double[] v = new double[n];
        for (int i = 0; i < n; i++) {
            // the small quadratic term keeps rows and columns from being multiples of each other
            v[i] = start + step * i + 0.003 * ((i * i) % 7);
        }
        return Nd4j.createFromArray(v).reshape('c', shape);
    }

    private static Stream<Arguments> unweightedCases() {
        return BACKENDS.stream().flatMap(backend -> Arrays.stream(UNWEIGHTED_LOSSES).map(l -> Arguments.of(backend, l)));
    }
}
