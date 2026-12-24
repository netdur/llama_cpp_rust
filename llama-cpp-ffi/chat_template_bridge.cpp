#include "chat_template_bridge.h"

#include "vendor/llama.cpp/common/chat.h"
#include "vendor/llama.cpp/common/fit.h"

#include <algorithm>
#include <cstring>
#include <nlohmann/json.hpp>

int32_t llama_chat_apply_template_with_kwargs(
    const struct llama_model * model,
    const char * tmpl_override,
    const struct llama_chat_message * chat,
    size_t n_msg,
    bool add_ass,
    const char * chat_template_kwargs_json,
    bool enable_thinking,
    char * buf,
    int32_t length) {
    try {
        if (chat == nullptr && n_msg > 0) {
            return -1;
        }

        common_chat_templates_inputs inputs;
        inputs.add_generation_prompt = add_ass;
        inputs.use_jinja = true;
        inputs.enable_thinking = enable_thinking;
        inputs.messages.reserve(n_msg);

        for (size_t i = 0; i < n_msg; ++i) {
            common_chat_msg msg;
            msg.role = chat[i].role ? chat[i].role : "";
            msg.content = chat[i].content ? chat[i].content : "";
            inputs.messages.push_back(std::move(msg));
        }

        if (chat_template_kwargs_json != nullptr && chat_template_kwargs_json[0] != '\0') {
            auto kwargs_json = nlohmann::ordered_json::parse(chat_template_kwargs_json, nullptr, false);
            if (kwargs_json.is_discarded() || !kwargs_json.is_object()) {
                return -1;
            }

            for (const auto & item : kwargs_json.items()) {
                if (item.key() == "enable_thinking") {
                    if (item.value().is_boolean()) {
                        inputs.enable_thinking = item.value().template get<bool>();
                    } else if (item.value().is_string()) {
                        return -1;
                    }
                }
                inputs.chat_template_kwargs[item.key()] = item.value().dump();
            }
        }

        const std::string tmpl = tmpl_override ? tmpl_override : "";
        auto templates = common_chat_templates_init(model, tmpl);
        if (!templates) {
            return -1;
        }

        const auto params = common_chat_templates_apply(templates.get(), inputs);
        const std::string prompt = params.prompt.str();
        const int32_t needed = static_cast<int32_t>(prompt.size());

        if (buf == nullptr || length <= 0) {
            return needed;
        }

        const int32_t n_copy = std::min<int32_t>(needed, length);
        if (n_copy > 0) {
            std::memcpy(buf, prompt.data(), static_cast<size_t>(n_copy));
        }
        if (n_copy < length) {
            buf[n_copy] = '\0';
        }

        return needed;
    } catch (...) {
        return -1;
    }
}

int32_t llama_chat_detect_thinking_markers(
    const struct llama_model * model,
    const char * tmpl_override,
    bool * supports_thinking,
    char * start_tag_buf,
    int32_t start_tag_len,
    char * end_tag_buf,
    int32_t end_tag_len) {
    try {
        const std::string tmpl = tmpl_override ? tmpl_override : "";
        auto templates = common_chat_templates_init(model, tmpl);
        if (!templates) {
            return -1;
        }

        common_chat_templates_inputs inputs;
        inputs.add_generation_prompt = true;
        inputs.use_jinja = true;
        inputs.enable_thinking = true;
        common_chat_msg msg;
        msg.role = "user";
        msg.content = "hi";
        inputs.messages.push_back(std::move(msg));

        const auto params = common_chat_templates_apply(templates.get(), inputs);

        if (supports_thinking != nullptr) {
            *supports_thinking = params.supports_thinking;
        }

        auto copy_tag = [](const std::string & src, char * dst, int32_t dst_len) {
            if (dst == nullptr || dst_len <= 0) {
                return;
            }
            const int32_t n_copy = std::min<int32_t>(static_cast<int32_t>(src.size()), dst_len - 1);
            if (n_copy > 0) {
                std::memcpy(dst, src.data(), static_cast<size_t>(n_copy));
            }
            dst[n_copy] = '\0';
        };

        copy_tag(params.thinking_start_tag, start_tag_buf, start_tag_len);
        const std::string end_tag = params.thinking_end_tags.empty() ? "" : params.thinking_end_tags.front();
        copy_tag(end_tag, end_tag_buf, end_tag_len);

        return 0;
    } catch (...) {
        return -1;
    }
}

int32_t llama_params_fit(
    const char * path_model,
    struct llama_model_params * mparams,
    struct llama_context_params * cparams,
    float * tensor_split,
    struct llama_model_tensor_buft_override * tensor_buft_overrides,
    size_t * margins,
    uint32_t n_ctx_min,
    enum ggml_log_level log_level) {
    if (path_model == nullptr) {
        return static_cast<int32_t>(COMMON_PARAMS_FIT_STATUS_ERROR);
    }
    try {
        std::vector<std::string> paths_model{ std::string(path_model) };
        const auto status = common_fit_params(
            paths_model,
            mparams,
            cparams,
            tensor_split,
            tensor_buft_overrides,
            margins,
            n_ctx_min,
            nullptr,
            log_level);
        return static_cast<int32_t>(status);
    } catch (...) {
        return static_cast<int32_t>(COMMON_PARAMS_FIT_STATUS_ERROR);
    }
}
