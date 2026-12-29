"""Fail when code we share with turian/torch2fmodel changes in one repository only.

Neither repository imports the other. Both pin one SHA-256 for each shared definition, so this runs
offline. After a change here, port it, then update the hash in both repositories.

A hash covers the syntax tree after these rewrites, so comments, docstrings and layout do not count:
- torchzimtohrli, Zimtohrli, zimtohrli( and sum_distance become torch2fmodel, TwoFModel,
  two_f_model( and sum_score. torch.distributed. becomes dist. and torch2fmodel.two_f_model( loses
  its module.
- torch2fmodel suspends torch.func transforms around a whole method (@_isolated) and we strip
  their wrappers afterwards (@_keeps_state_unwrapped) or suspend them around a few lines. Both
  decorators and `with _outside_func_transforms():` are ignored, so that handling is not compared.
- torch2fmodel refuses MPS where it places a state. That check is ignored.
- self._device_guard() reads as _cuda_device_guard(self.sum_score.device).
- The fields that only name the build are ignored in an observation.
- An observer's observe_recipe in compiled_jacobian.py is compared from its first inner function on.
  The lines before load inputs in each scorer's own dtype.
"""
import ast
import hashlib
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]

INPUTS = "src/torchzimtohrli/_inputs.py"
METRIC = "src/torchzimtohrli/metric.py"
AUDIT = "tools/multigpu_audit.py"
DIST_SYNC = "tools/verification/observe_metric_dist_sync.py"
SYNC_RESET = "tools/verification/observe_metric_sync_reset.py"
COMPILED = "tools/verification/observe_compiled_jacobian.py"
DEPENDENCIES = "scripts/dependencies.py"
CUDA_AUDIT = "tools/cuda_audit.py"
SCORE_WAV = "examples/score_wav.py"
DISTRIBUTED_EVAL = "examples/distributed_eval.py"
METRIC_STATE = "tools/observe_metric_state_v2.py"
CHECKPOINT = "tools/verification/observe_selective_checkpoint_metric.py"
DEVICE_LINT = "tests/test_cuda_multigpu_audit.py"
INTERRUPTS = "tests/test_metric_walk.py"
CITATION = "tools/citation.py"
COMPILE_TIMES = "benchmarks/compile_times.py"

# Each row starts with the file name in torch2fmodel, so that both repositories pin the same keys.
SHARED = (
    ("metric.py", METRIC, (
        "_INTEGER_STATE_DTYPES", "_INT64_MAX", "_scalar_float", "_scalar_int", "_distributed_sync_active",
        "_distributed_available", "_in_autograd_backward", "_check_state_addition", "_refuse_while_synced",
        "_ScopedKeysView", "_ScopedDefaults", "_RestoreOnError", "_run_wrapped_update",
        "TwoFModel._canonicalize_loaded_state", "TwoFModel._normalize_merge_state",
        "TwoFModel._restore_on_error", "TwoFModel._wrap_compute", "TwoFModel._wrap_update",
        "TwoFModel._check_ranks_in_step", "TwoFModel.sync", "TwoFModel.unsync", "TwoFModel.merge_state",
        "TwoFModel.load_state_dict", "_CopiedOutsideTransforms", "TwoFModel.__reduce_ex__", "TwoFModel.state_dict",
        "_MAX_SUM_PER_EXAMPLE", "_unwrapped", "_validate_state_pair", "TwoFModel._canonicalize_state_tensor",
        "TwoFModel._copy_state_dict", "TwoFModel._detach_state", "TwoFModel._forward_calls",
        "TwoFModel._inside_forward", "TwoFModel._out_of_step", "TwoFModel.reset",
    )),
    ("reducers.py", METRIC, ("_exit_inference",)),
    ("reducers.py", INPUTS, ("_get_unwrapped", "_inside_functionalize", "_is_batched", "_transform_levels")),
    ("multigpu_audit.py", AUDIT, (
        "_VIEW_POSITIONS", "_unrecorded_profiler_ops", "_backward_in_place_replays",
        "_signature", "_clone_call", "_free_port",
    )),
    ("metric_dist_sync.py", DIST_SYNC, ("_pair", "_outcome", "observe_rank", "observe", "observe_recipe")),
    ("metric_sync_reset.py", SYNC_RESET, ("_Interrupting", "_InterruptingItems", "observe", "observe_recipe")),
    ("compiled_jacobian.py", COMPILED, ("_compiled", "observe_recipe")),
    ("dependencies.py", DEPENDENCIES, (
        "_COMMENT_RE", "_WORD", "_UV_BUILD_RE", "_PINNED_SPEC_RE", "_PEP723_START_RE", "_PEP723_BLOCK_RE",
        "_LAUNCHER_PACKAGE_NAMES", "_PACKAGE_VAR_RE", "_PIP", "_UNREAD", "_INLINE_PIP_INSTALL_RE", "_INLINE_PIP_STOP_RE",
        "_PIP_VALUE_FLAGS", "_MATRIX_EXPR_RE", "require", "_resolve_matrix_rows", "parse_pinned_spec",
        "_check_inline_pip_string", "_added_terms", "_command_text", "_check_pip_argv",
        "_check_launcher_command", "_docstring_nodes", "_commands", "_cache_is_off", "audit",
        "HEX64", "require_setup_uv_checksum", "_package_join", "_rebinds_shlex", "github_tags", "audit_queries",
    )),
    ("citation.py", CITATION, ("git", "check_schema", "citation")),
    ("compile_times.py", COMPILE_TIMES, ("SCORERS", "MODES", "RATE", "installed", "measure", "main")),
    ("cuda_audit.py", CUDA_AUDIT, (
        "_CUDA_REPO", "CUDA_KEYRING_SHA256", "SANITIZER_VERSION", "SANITIZER_SHA256", "_SANITIZER_DEB",
    )),
    ("score_wav.py", SCORE_WAV, (
        "_SENTINEL_SIZE", "_WAVE_FORMAT_PCM", "_WAVE_FORMAT_EXTENSIBLE", "_PCM_SUBFORMAT", "_SAMPLE_RATE",
        "_MAX_FILE_BYTES", "_format_chunk_id", "_read_regular_bytes", "_read_pcm16_samples",
    )),
    ("distributed_eval.py", DISTRIBUTED_EVAL, ("main",)),
    ("metric_state_v2.py", METRIC_STATE, (
        "_DTYPES", "tensor", "state", "seeded", "snapshot", "merge", "merge_cases", "load_case", "collection",
    )),
    ("selective_checkpoint_metric.py", CHECKPOINT, ("_bits", "_noise", "_later", "_region", "_run")),
    ("test_cuda_multigpu_audit.py", DEVICE_LINT, (
        "_import_aliases", "_device_params", "_CACHE_NAMES", "_is_normalize_call", "_held", "_held_names",
        "_device_index", "_passes_normalized", "_raw_device_key_line",
    )),
    ("test_metric_distributed.py", INTERRUPTS, ("_run_traced", "_losing_late_interrupts")),
)

FINGERPRINTS = {
    "metric.py:_INTEGER_STATE_DTYPES": "6988a13a9ed11d0cb809aacd529d1eaa3bf4703969ab2ae45937656feea952e2",
    "metric.py:_INT64_MAX": "5b78d064f75edaafba9b3fb16ccf25fbeda84a6eb985c2b1f89fbab7408bec05",
    "metric.py:_scalar_float": "6a69db0c83036fb2e86f42307f2d7de7aa1ac0cfa39f5ee8496d98d6a60b323c",
    "metric.py:_scalar_int": "f340c55c1b211a03d3fc6346949e82e92b0b8fe052a4a48ecf4676381cefb3f7",
    "metric.py:_distributed_sync_active": "11df77586a8a0d32ff1146aeeac1ad0b66533c305f9af6067b773941ece9a729",
    "metric.py:_distributed_available": "7cd17e4186f3ca1d647f51191799847b0507719816cd2626b68e91f3c1d8ca48",
    "metric.py:_in_autograd_backward": "9e3c25e57f4881d3a611cbfded496e3f068bd0babf4fb64e4a3cf7eb5cf79492",
    "metric.py:_check_state_addition": "1afae1a6964d8346eebcaf84aa726f13fb0870c212cb79226dca3933b1415e4f",
    "metric.py:_refuse_while_synced": "1b01223c3424ccbc1791f24f8eb1ef811d1e935ec2606f3faf7085ae704b2ef7",
    "metric.py:_ScopedKeysView": "ed6490dd4ef9733e9814a2eba13459615ed32ebd092364d8ba9afd39474dd8d2",
    "metric.py:_ScopedDefaults": "06c5a0102f69c7870168da47703056e2ad432ca1ec0f146685a9ba214869ef86",
    "metric.py:_RestoreOnError": "dd613a6f887cf3c484819f678eb985c8be2aa3db16919f6291f4d8334b7edb6e",
    "metric.py:_run_wrapped_update": "7500432582bafb09232785361f824d976df8535d242d1a249d910c39449f4176",
    "metric.py:TwoFModel._canonicalize_loaded_state": "f73b29b3736b2b87c5a3ed9faf7fcb65a4c8b8ff23a45837e416f8ed3ab3598e",
    "metric.py:TwoFModel._normalize_merge_state": "0dd37cecbea6ed03df12a06b6eb1827b10974485fdcf1980c9d818f4a6da6bb9",
    "metric.py:TwoFModel._restore_on_error": "30c12d50cdcdfeb80c1bad1fb2de108e28966ec4b1e191736afe0c048ff0b66d",
    "metric.py:TwoFModel._wrap_compute": "b78a23e3a560dad759887ed465cbbd18f7d649cd1b3b3a723f1e99b3555679f7",
    "metric.py:TwoFModel._wrap_update": "501afeb47652113e925eabe849f2c00d929f50c6c6b9bb7aa2ebc27b4eb77ddf",
    "metric.py:TwoFModel._check_ranks_in_step": "111080e89b56acd53f865961eccda1577d169662c6613fc45ef81c63a0b1981e",
    "metric.py:TwoFModel.sync": "d379eebb6ce94b76eb66ace5902c9bdba1e09b857c135f2bb96ffe98245b4d6d",
    "metric.py:TwoFModel.unsync": "9b562559257c372060596ec4152f220db09a9357b800d3a7fd67e51b3a93f8a1",
    "metric.py:TwoFModel.merge_state": "edee5471765354bb7b6d19ddc84a0e33402a9f181049484087e379e9bd2fa1e9",
    "metric.py:TwoFModel.load_state_dict": "21830f54c98579e5c03a9dd4188f2fc219362141070c9c1cc8c7814896dc6ef0",
    "metric.py:_CopiedOutsideTransforms": "89df294d9c4aec4e5d6d3db06e5884f14d4e273c5a501910f4e0ba1763e2ca75",
    "metric.py:TwoFModel.__reduce_ex__": "249730f247573821f9c7afaf230051bb5ae4b8868fa12050bb45b18f1e4f06b6",
    "metric.py:TwoFModel.state_dict": "1607243ab0ee13f5c4493b4ecde8a0754f3a334e7e18730a7ab7d68a3264a28c",
    "metric.py:_MAX_SUM_PER_EXAMPLE": "02408ce9f9c1a26552f903d773ed4864cf47712361b772dfb5337fb54d36909c",
    "metric.py:_unwrapped": "afeffd4d5f72349e12972b8721a752fdbfb938a8ba580621122921c55fbf5d89",
    "metric.py:_validate_state_pair": "35a9fe9e8be4ed8a8740b2d1048b18b8b44ef713f45fa37c8c2dc2d3c1d3dee7",
    "metric.py:TwoFModel._canonicalize_state_tensor": "58878f81c8ff0de0ce2d9aa2be276a320e840494cbf7603d99fd36415f3bf659",
    "metric.py:TwoFModel._copy_state_dict": "3d0c9145654678ccdd08bcdd525f1b51efcdd7ba4c4182a34a50d4637025b6f8",
    "metric.py:TwoFModel._detach_state": "4ed8d35f1a085d22eb456857a14aee1186bcf55a1c5befb5bf9025a762d52ae1",
    "metric.py:TwoFModel._forward_calls": "2e943a7bbe0d104629d35c0c7efab07da79ef5d1ecab514ac84a323c74fc7952",
    "metric.py:TwoFModel._inside_forward": "82e3bfaba8570dfa47f06a92618190ae866ca17185751dbfa8c6908f04f30988",
    "metric.py:TwoFModel._out_of_step": "9521e9ea92ae6a55e61425d1e3ef9f9fea36b3e15507286edd51c08dc4290c66",
    "metric.py:TwoFModel.reset": "df9484659f8cbec98da1b1de0be55e5bf2c60100fcc865c2f6e68c8eef49cfec",
    "reducers.py:_exit_inference": "7906a3a8efeece2ee8aa832fd1fb6b77048af8b85e89c50bdd194732beb2720d",
    "reducers.py:_get_unwrapped": "7309ebd1858bcf4a96076e1dd1cd1cf68ada32b85684ce9281f40c80c2cd8a5a",
    "reducers.py:_inside_functionalize": "ec15e6bbfcbb8898b8e7f1e37866cd65f54675adc6f612adec0d25e3ad2460f7",
    "reducers.py:_is_batched": "8546b7bbca94269d87782f6223347720ea69f0613106a074ff94232e76f9d95d",
    "reducers.py:_transform_levels": "78833dc0f05e79777dd5002a38e2ee4f5f8aed2936e6f93cdfa2d0c583f339de",
    "multigpu_audit.py:_VIEW_POSITIONS": "abc97dc628e85aa64ff26957dff379f27b0dde1cfb15b26fcbd5122d716c9ad3",
    "multigpu_audit.py:_unrecorded_profiler_ops": "acf82c6b676055e4f576563eb71420726090bf3d8de15e614029f483cde29458",
    "multigpu_audit.py:_backward_in_place_replays": "3eaa2b2cfbef24aa4bec83549b6970411b048725836c5bd3d2e26838775cc930",
    "multigpu_audit.py:_signature": "b468018db619bc9df4233a40bb04c55f20f7b41fdc65de03995c824678e2642a",
    "multigpu_audit.py:_clone_call": "e04d55ea63baebcc165a9094b43a4d7176977fa4b9dbec8f939a72b6f2c97c02",
    "multigpu_audit.py:_free_port": "86e281982bcbdba66bc68b210cb8d49523494fa3f31b303b4b1e87d4997bbba9",
    "metric_dist_sync.py:_pair": "81c8eef099d785776b8350dd97a272b1ee305d710a111d5f74e1941f483fd707",
    "metric_dist_sync.py:_outcome": "ef861c16558dcd20f71f4c88bf6f89bdddf48698418b2b711c99928ddea137b0",
    "metric_dist_sync.py:observe_rank": "a77fb161146017a26c16b06ae786e770e06d226869764558de32fe603ed9263b",
    "metric_dist_sync.py:observe": "a3b0a9f98f79cdb5723a74f7411c52e7d12b712b90e9c979ca099086407abe63",
    "metric_dist_sync.py:observe_recipe": "aa9c8364fe413f73e9082c80733e9c4c7a65872a3517ff366c8a0198c15a5586",
    "metric_sync_reset.py:_Interrupting": "b1f1e37044b3e08f56b91afbf6186c238d954c57a86f1504a7127625551e87b6",
    "metric_sync_reset.py:_InterruptingItems": "531de9706fc3377bb070f1ce43d15b6601c71ee03489c9daaa7ed32444484e08",
    "metric_sync_reset.py:observe": "ea0969491ebadf554b3b2b7c7a714df428bd1ab0c9408c10f0ff5a7fecb50f09",
    "metric_sync_reset.py:observe_recipe": "349af4408523e9e6b0d83b7feb5651f3f611bfea658d7096d83d6faec6dba01e",
    "compiled_jacobian.py:_compiled": "9f881119569cc108dfa650f0e64097273569e2ce876048fc61e820e09890f178",
    "compiled_jacobian.py:observe_recipe": "bbb389cab45c9dc70f8a92205bafe447e172249d3189a689f81e0d6f1c998767",
    "dependencies.py:_COMMENT_RE": "67a0bc3e743edb1dea882a77bbffc969af25c9ffa1e2463682ebb3a63b24c478",
    "dependencies.py:_WORD": "e098aa8c30baba6a46480d4180fa57c83789adb997e527d46fbf069eea6bfe26",
    "dependencies.py:_UV_BUILD_RE": "2a0b458953889ae622ea4acc0717f1d2c47d31f0f5d6c851a91ae3b6c22e9769",
    "dependencies.py:_PINNED_SPEC_RE": "78d60a15d38450feaee6c263a5ce464524d8d179c2c42780f8f425f45c8025bf",
    "dependencies.py:_PEP723_START_RE": "1015fb282dc528568efa2d2bfab11aa3f5265d44ac120ca3ba696864e08e2a69",
    "dependencies.py:_PEP723_BLOCK_RE": "eccd28945dda82b6af699ff1edfbabcbe61b1e57ac73fc2f12b0bbc445ffb323",
    "dependencies.py:_LAUNCHER_PACKAGE_NAMES": "3a133c656129bdd7dc81adda5640c36dc2d53d2a710190b548e9809ebaa388a7",
    "dependencies.py:_PACKAGE_VAR_RE": "1031d3442498b24584b75930b9e5be3896446c6d10004ea8494d6006f70f874e",
    "dependencies.py:_PIP": "0f8a959ca6528a090b7b26ddc0472f9065c99dc5e190cd48f98233c96cf40a64",
    "dependencies.py:_UNREAD": "38e4e54d9d030f7ab87c61799fb39a21d38617016049dff9f1702b71e818c347",
    "dependencies.py:_INLINE_PIP_INSTALL_RE": "8cd3bf7695838d0f73442471075f22ba030350c9e1ed35c0b492b790637e40f8",
    "dependencies.py:_INLINE_PIP_STOP_RE": "23b371587eeed191e9ad12e23c1429022bf9b2e7467c46f6bc6753e125c17c08",
    "dependencies.py:_PIP_VALUE_FLAGS": "c9f6c87168e4058ca032fad20fcabd86fa3fe244d9b2af80cfd8ba5e82a5e6df",
    "dependencies.py:_MATRIX_EXPR_RE": "4b7bd3657ed818b9209a6a710517afc01621185ebe25540582c0919b495b868f",
    "dependencies.py:require": "7727895b6facb862d29f84c888b9e5a5f6ea8fd0a1dd0635bc30af24f746a8dd",
    "dependencies.py:_resolve_matrix_rows": "38f23b6c7e18fd96b81dbcef9513493c1b50a23f87e1c00e3d471eaf3d6d38fb",
    "dependencies.py:parse_pinned_spec": "4ab375861cf603f35cb99837f331a7e40e7007bee18012bff66034bbcb431ed2",
    "dependencies.py:_check_inline_pip_string": "b48de73f25a2b62060202f61321d0ab2ce90d7ea1a54c8ab5c90e30d700cee33",
    "dependencies.py:_added_terms": "d9a819b0e75544eff6d9ba1134a27c27dde963fe2b407981df2b7bdf8f991ad5",
    "dependencies.py:_command_text": "d4c5af6f68537574beba3ee73cbae543b8a479aabaf16d7f6d48ef9ea6773af5",
    "dependencies.py:_check_pip_argv": "0061604c356837377f3a2757a0544702c889a7d3f421d5287adda15e95c1bf36",
    "dependencies.py:_check_launcher_command": "d2ff63f85111122e64440027516481a18ed72b13153dd88290dade8931f49b95",
    "dependencies.py:_docstring_nodes": "67b7bbfc4d1088826aed5c34f810fb50b808d149758ac3dbf87b4c5bf190af5e",
    "dependencies.py:_commands": "a924c6f5ab0265dc051ac2ce29f911b4246e0170bad4af566dd11996bf798377",
    "dependencies.py:_cache_is_off": "cb8df77eec12b959ca2cb05b38f634d2f60744093daeecc9b29c7c2afdea9d27",
    "dependencies.py:audit": "0ff180678e00e8c9ceb7501281938a5fb646392ef65cd669ba0c187a3193d9ff",
    "dependencies.py:HEX64": "4897304be47fb6ca6bbb110dd3a722e351b7de142d1b7bc102952a4d5e1a80b9",
    "dependencies.py:require_setup_uv_checksum": "0320de4433a99238ffe47188850e000d61eed1ed791a8b204384ccab955329f0",
    "dependencies.py:_package_join": "50c0ecc584df8e58dec3faa12f42cd3f9eb13ab68ba2d97e58a3bb7fd5313977",
    "dependencies.py:_rebinds_shlex": "ca324580e4b44fec7ae7017087dc82833f0b76b7bd650bf80031520facc10793",
    "dependencies.py:github_tags": "9829007e5a598b227c25637923bcef2375511088e03806fadf3ff8361e42dd25",
    "dependencies.py:audit_queries": "26fdec46d02e26e4826d7e1a91eb6020606cda1f3d56b688c1058930ec822f1e",
    "citation.py:git": "e457d074d7e56b473bef3fd076764839cdd33d5e9985783ea741382661233950",
    "citation.py:check_schema": "a04a63ba27bdac0d9b8d6bbe3a23ad7a158dc9f53f986941bf154737aab899ae",
    "citation.py:citation": "5fcd96a07cf8353ba27d5105a52cf73396e1b2d1efbc788b720460b126851089",
    "compile_times.py:SCORERS": "454d45ac07d5b412d55911706fdf7c9c2f560725aee484e293acd473ae2b5d29",
    "compile_times.py:MODES": "10943fe7239c9bdc792db568468450d75226921874075fb7d7f56946a487dd1b",
    "compile_times.py:RATE": "f475f4adb5335f837368826ffe492e76e86fad75e1a7c76cfc965df22a815eb1",
    "compile_times.py:installed": "3e4a4afa42cd33b1ad96d95c0b67a3f6e950f6361ba4090f37bf63f420d1abfb",
    "compile_times.py:measure": "c1914b6931c72fb30c34cb747eaa49c3d2909da2497aff121310b71c9676c5e0",
    "compile_times.py:main": "2064a8ea7c0971726136d91d2745f748bbe49f4848658e976123c336e9c53c43",
    "cuda_audit.py:_CUDA_REPO": "a8a66f903288efbfa804748bf108ddf1ac6dcd0019ff706e442d2af9c0aecc17",
    "cuda_audit.py:CUDA_KEYRING_SHA256": "e8ae78493422dd111bc6de12d269fa52c353da413a9f506b42da33472443e120",
    "cuda_audit.py:SANITIZER_VERSION": "0064930c1b022055baf8c8b878fb5ab18168e4c0ae54529711721f6769438123",
    "cuda_audit.py:SANITIZER_SHA256": "fdfaa195e2fe189c8aee8acc52b65e840bf428ded2fbd18cc316b45fcebda62f",
    "cuda_audit.py:_SANITIZER_DEB": "eb847c1b0390aa312a77d6d2b44b15f9cc174fb9498b21a7a4a2765a1267416b",
    "score_wav.py:_SENTINEL_SIZE": "f51debd5759268590db30f03025a6300c1bd2510ff79cf29da86ac4f8ef852e4",
    "score_wav.py:_WAVE_FORMAT_PCM": "62fcd507b55c6ae9ad0efaf6e05477ef258e25b6846908ffbae84b7e5b679ff3",
    "score_wav.py:_WAVE_FORMAT_EXTENSIBLE": "9ef36dfbaf7fba3ce3643de24f86ff069ed6e331d76c84d7952eef59e1c19cff",
    "score_wav.py:_PCM_SUBFORMAT": "9426303ee7defb5a2c9cf31c32fd52fa6b0a1ac20355669945d30b2833f937db",
    "score_wav.py:_SAMPLE_RATE": "f6ae003f3004ee231423aff581e530a615ef762869ea4211b3e2bf3a2d3b45b3",
    "score_wav.py:_MAX_FILE_BYTES": "daa2d9ccd99340f506a82735b510d3abb0fd55ea6e80af2529f52876a063f777",
    "score_wav.py:_format_chunk_id": "0d2876b755c5bbfd797b3108b1e817fc6fd3fd1211a92abd9c974cceaa521d35",
    "score_wav.py:_read_regular_bytes": "6b4505f0ffd6906f3e6c09e33f5accbc81d4fcb011b0ec59917bee722ee53ade",
    "score_wav.py:_read_pcm16_samples": "453e8f5ea20e81413f88e6cf24973f6703ca08ef39f7d5ee31efce90ac9169c2",
    "distributed_eval.py:main": "9c4b692bd902245eb22e6affe491523da845866a5c5198dbee4ad42bc913ab4d",
    "metric_state_v2.py:_DTYPES": "b55e425ef8efc0922da2e77541da2dc4c56e45dda92f78c5dbb8624d87450aa4",
    "metric_state_v2.py:tensor": "09733501e14d1b5eacee4fcabad76b7a55567667282d9ebca90827b29bd499ff",
    "metric_state_v2.py:state": "b43fcd1e15ed807657d0be0f71c3095cd2b92f8cdbc513a18b6dbaa3e3b39fb8",
    "metric_state_v2.py:seeded": "e5c37598217ed5bfa94235ea3cc1a82a168fb19aa6a13112ce5c04fff6b2891e",
    "metric_state_v2.py:snapshot": "b7bde83e48568da7590181018989ff2760e296c37b491b56b8bd50059ba5128f",
    "metric_state_v2.py:merge": "255f4bf633bb765e4db135d2d1ecca20efeb259383918be37a72033a69e5a222",
    "metric_state_v2.py:merge_cases": "3c1c2e7a1ced3f8d09c747d872b2ef484b3f9e8d46557c219d6f1ef8e590acea",
    "metric_state_v2.py:load_case": "65e25ab080be7b3fb64e77864432edc0303f8f14c529330d2395e2e2b1bd912f",
    "metric_state_v2.py:collection": "f6660097735cbf5b1b9eb891dfe8b7df63c437f53258d54d515dd6d5439e917e",
    "selective_checkpoint_metric.py:_bits": "0f25220b57bde38db3bb932b6548a87de54f8af320b6ef1e0f58276f4c011ff2",
    "selective_checkpoint_metric.py:_noise": "3b6a20073f21190cd04c0b1a1e0a9a5524df03fa1755abf1055fc8eca8faa515",
    "selective_checkpoint_metric.py:_later": "b31e2c5667588841eddc52f19525e83b18dc802975ef6ae421e800b991884625",
    "selective_checkpoint_metric.py:_region": "21492c6094f66da81985160562cdae8d08d86abe12540c8d725baa8a4d7d80a7",
    "selective_checkpoint_metric.py:_run": "5d891e11b5f3ed26b56338e96b46c2de2c26aa28a243bc8b6f5cd283e7a1a949",
    "test_cuda_multigpu_audit.py:_import_aliases": "6d1e718e751554f70723eaf9dc0b0f7925e2d5a133c6816599bd7df20519d9c9",
    "test_cuda_multigpu_audit.py:_device_params": "53c7e0f2ed9edba597696c4f74087734bca824c5d1ef904c8e049baf3820b905",
    "test_cuda_multigpu_audit.py:_CACHE_NAMES": "37e00187ede81a9b4bd575a480a1d671539e01b9cca484772af01ed56ab6f8e1",
    "test_cuda_multigpu_audit.py:_is_normalize_call": "20f2d875c18e87caa0c456b4ccd849b316baa315a6a3370236f1d6cc54f9b32d",
    "test_cuda_multigpu_audit.py:_held": "83da66a51d00d6b5bb76d9be7728fc137795e9048bd1fcbc74ff678cdfaffcde",
    "test_cuda_multigpu_audit.py:_held_names": "ad4d7c4276e8adf50f01b8700906748b3ef68fb7b9e39ef062bcd710ca5f067d",
    "test_cuda_multigpu_audit.py:_device_index": "ea852edb896bb3758950e8a9d659847f12667106b821b24ecec3c2e015281754",
    "test_cuda_multigpu_audit.py:_passes_normalized": "8a3b98584d80745f0b9ed7f9f13fb6182ec723454d73d50c60f24ea7e60a964f",
    "test_cuda_multigpu_audit.py:_raw_device_key_line": "cee65359612f423b209e77e4d3bc3fff359c5b5de16226f6303b795433dd5b37",
    "test_metric_distributed.py:_run_traced": "4396204403985e3ffc16af4a91c8081abed26205624e01e02fca21a97847a973",
    "test_metric_distributed.py:_losing_late_interrupts": "9c5ee274a6178bc865e7ef5d0c7eb812a28e75394f593a194d21571ff856ca27",
}

_RENAMES = (("torchzimtohrli", "torch2fmodel"), ("Zimtohrli", "TwoFModel"), ("sum_distance", "sum_score"),
            ("torch.distributed.", "dist."),
            ("zimtohrli(", "two_f_model("), ("torch2fmodel.two_f_model(", "two_f_model("))
_TRANSFORM_DECORATORS = {"_isolated", "_keeps_state_unwrapped"}
_MPS_CHECK = "if target_device.type != 'meta':\n    _check_supported_device(target_device)"
_BUILD_FIELDS = {"schema", "recipe_sha256", "python", "torch", "torchmetrics", "torch2fmodel_version"}


class _Normalize(ast.NodeTransformer):
    def _definition(self, node):
        if ast.get_docstring(node) is not None:
            node.body = node.body[1:]
        node.decorator_list = [d for d in node.decorator_list
                               if not (isinstance(d, ast.Name) and d.id in _TRANSFORM_DECORATORS)]
        self.generic_visit(node)
        return node

    visit_FunctionDef = visit_ClassDef = _definition

    def visit_With(self, node):
        self.generic_visit(node)
        names = [ast.unparse(item.context_expr) for item in node.items]
        return node.body if names == ["_outside_func_transforms()"] else node

    def visit_If(self, node):
        self.generic_visit(node)
        return None if ast.unparse(node) == _MPS_CHECK else node

    def visit_Call(self, node):
        self.generic_visit(node)
        match = re.fullmatch(r"(self|metric)\._device_guard\(\)", ast.unparse(node))
        if match:
            return ast.parse(f"_cuda_device_guard({match[1]}.sum_score.device)", mode="eval").body
        return node

    def visit_Dict(self, node):
        self.generic_visit(node)
        # A key of None unpacks installation.receipt(), which holds only build fields.
        kept = [(key, value) for key, value in zip(node.keys, node.values)
                if key is not None and not (isinstance(key, ast.Constant) and key.value in _BUILD_FIELDS)]
        node.keys, node.values = [k for k, _ in kept], [v for _, v in kept]
        return node


def _canonical(node):
    """Like ast.dump, but without the empty fields that differ between Python versions.

    Python 3.15 gives every import is_lazy=0. A lazy import sets it, so that one still counts.
    """
    if isinstance(node, list):
        return "[" + ",".join(map(_canonical, node)) + "]"
    if not isinstance(node, ast.AST):
        return repr(node)
    fields = ",".join(f"{name}={_canonical(value)}" for name, value in ast.iter_fields(node)
                      if value is not None and value != [] and (name, value) != ("is_lazy", 0))
    return f"{type(node).__name__}({fields})"


def _bound(node):
    """Return every name that a statement binds in its own scope, also inside an if or a try."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return [node.name]
    if isinstance(node, ast.alias):
        return [node.asname or node.name.partition(".")[0]]
    if isinstance(node, ast.Name):
        return [node.id] if isinstance(node.ctx, ast.Store) else []
    if isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
        return []
    return [name for child in ast.iter_child_nodes(node) for name in _bound(child)]


def _find(body, name):
    found = [node for node in body for bound in _bound(node) if bound == name]
    if len(found) != 1:
        raise LookupError(f"Expected one definition of {name}, found {len(found)}")
    return found[0]


def fingerprint(source, qualified, *, from_first_function=False):
    for old, new in _RENAMES:
        source = source.replace(old, new)
    node = ast.parse(source)
    for name in qualified.split("."):
        node = _find(node.body, name)
    node = _Normalize().visit(node)
    if from_first_function:
        start = next(i for i, child in enumerate(node.body) if isinstance(child, ast.FunctionDef))
        node = node.body[start:]
    return hashlib.sha256(_canonical(node).encode()).hexdigest()


class SharedCode(unittest.TestCase):
    maxDiff = None

    def test_shared_definitions_have_not_drifted(self):
        actual = {}
        for label, path, names in SHARED:
            source = (ROOT / path).read_text(encoding="utf-8")
            for name in names:
                actual[f"{label}:{name}"] = fingerprint(
                    source, name, from_first_function=(path, name) == (COMPILED, "observe_recipe"))
        self.assertEqual(actual, FINGERPRINTS, "Shared code changed. Port the change to turian/torch2fmodel, "
                         "then update the hash here and in its tests/test_shared_with_torchzimtohrli.py.")

    def test_a_change_shows_and_a_comment_does_not(self):
        source = 'def f(x):\n    """Doc."""\n    return x > 0\n'
        same = "def f(x):\n    # Another comment.\n    return x > 0\n"
        self.assertEqual(fingerprint(source, "f"), fingerprint(same, "f"))
        self.assertNotEqual(fingerprint(source, "f"), fingerprint(source.replace(">", ">="), "f"))
        for later in ("def f(x):\n    return False\n", "f = print\n", "f: object = print\n", "f, g = print, 1\n",
                      "if g:\n    def f(x):\n        return False\n", "try:\n    pass\nexcept OSError:\n    f = print\n",
                      "from builtins import print as f\n", "import f.g\n"):
            with self.subTest(later=later), self.assertRaisesRegex(LookupError, "found 2"):
                fingerprint(source + later, "f")


if __name__ == "__main__":
    unittest.main()
