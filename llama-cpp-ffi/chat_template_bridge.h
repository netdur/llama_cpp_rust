#pragma once

#include "llama.h"

#ifdef __cplusplus
extern "C" {
#endif

int32_t llama_chat_apply_template_with_kwargs(
    const struct llama_model * model,
    const char * tmpl_override,
    const struct llama_chat_message * chat,
    size_t n_msg,
    bool add_ass,
    const char * chat_template_kwargs_json,
    bool enable_thinking,
    char * buf,
    int32_t length);

int32_t llama_chat_detect_thinking_markers(
    const struct llama_model * model,
    const char * tmpl_override,
    bool * supports_thinking,
    char * start_tag_buf,
    int32_t start_tag_len,
    char * end_tag_buf,
    int32_t end_tag_len);

int32_t llama_params_fit(
    const char * path_model,
    struct llama_model_params * mparams,
    struct llama_context_params * cparams,
    float * tensor_split,
    struct llama_model_tensor_buft_override * tensor_buft_overrides,
    size_t * margins,
    uint32_t n_ctx_min,
    enum ggml_log_level log_level);

#ifdef __cplusplus
}
#endif
