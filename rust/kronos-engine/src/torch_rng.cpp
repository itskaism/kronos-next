#include <ATen/CPUGeneratorImpl.h>
#include <ATen/Context.h>
#include <ATen/ops/multinomial.h>
#include <cstdio>

// Keep C++ ownership on this side. Neither an exception nor an ATen value crosses the C ABI.
extern "C" void *kronos_generator_new(int device, uint64_t seed, char *error, size_t size) noexcept {
    try {
        auto gen = device < 0 ? at::detail::createCPUGenerator(seed)
            : at::globalContext().getAcceleratorHooksInterface(at::kCUDA).getNewGenerator(device);
        gen.set_current_seed(seed);
        return new at::Generator(std::move(gen));
    } catch (const std::exception &ex) { std::snprintf(error, size, "%s", ex.what()); return nullptr; }
}
extern "C" void kronos_generator_free(at::Generator *gen) noexcept { delete gen; }
extern "C" bool kronos_multinomial(at::Generator *gen, const at::Tensor *probs, at::Tensor *out,
                                    char *error, size_t size) noexcept {
    try {
        *out = at::multinomial(*probs, 1, false, *gen).squeeze(1);
        return true;
    } catch (const std::exception &ex) { std::snprintf(error, size, "%s", ex.what()); return false; }
}
