#ifndef NN_UTILITY_MODEL_EVAL_SCOPE_HPP
#define NN_UTILITY_MODEL_EVAL_SCOPE_HPP

/**
 * @file ModelEvalScope.hpp
 * @brief RAII guard that puts a model in evaluation mode (train(false)) for one scope.
 *
 * A layer whose forward differs between training and evaluation (tdBN: batch statistics vs
 * running averages) must see train(false) on every evaluation pass; without it, a test batch is
 * normalised by its own statistics, so a sample's output depends on the other samples in the
 * batch, and the running averages absorb the test data. The destructor restores train(true):
 * evaluation in this project always happens between or after training passes.
 *
 * The Trainer accepts any model type with forward/backward/params (trainer_genericity_gtest); a
 * type without train(bool) has no training and evaluation modes, so there is nothing to switch.
 */
template <typename Model>
class ModelEvalScope
{
   public:
    explicit ModelEvalScope(Model& model) : model_(model)
    {
        if constexpr (kHasModes) model_.train(false);
    }

    ~ModelEvalScope()
    {
        if constexpr (kHasModes) model_.train(true);
    }

    ModelEvalScope(const ModelEvalScope&) = delete;
    auto operator=(const ModelEvalScope&) -> ModelEvalScope& = delete;
    ModelEvalScope(ModelEvalScope&&) = delete;
    auto operator=(ModelEvalScope&&) -> ModelEvalScope& = delete;

   private:
    static constexpr bool kHasModes = requires(Model& m) { m.train(false); };
    Model& model_;
};

#endif // NN_UTILITY_MODEL_EVAL_SCOPE_HPP
