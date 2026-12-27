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
CITATION = "tools/citation.py"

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
    ("multigpu_audit.py", AUDIT, ("_VIEW_POSITIONS", "_unrecorded_profiler_ops", "_backward_in_place_replays")),
    ("metric_dist_sync.py", DIST_SYNC, ("_pair", "_outcome", "observe_rank", "observe", "observe_recipe")),
    ("metric_sync_reset.py", SYNC_RESET, ("_Interrupting", "_InterruptingItems", "observe", "observe_recipe")),
    ("compiled_jacobian.py", COMPILED, ("_compiled", "observe_recipe")),
    ("dependencies.py", DEPENDENCIES, (
        "_COMMENT_RE", "_WORD", "_UV_BUILD_RE", "_PINNED_SPEC_RE", "_PEP723_START_RE", "_PEP723_BLOCK_RE",
        "_LAUNCHER_PACKAGE_NAMES", "_PACKAGE_VAR_RE", "_PIP", "_INLINE_PIP_INSTALL_RE", "_INLINE_PIP_STOP_RE",
        "_PIP_VALUE_FLAGS", "_MATRIX_EXPR_RE", "require", "_resolve_matrix_rows", "parse_pinned_spec",
        "_check_inline_pip_string", "_added_terms", "_command_text", "_check_pip_argv",
        "_check_launcher_command", "_docstring_nodes", "_commands", "_cache_is_off", "audit",
    )),
    ("citation.py", CITATION, ("git", "check_schema", "citation")),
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
    "metric.py:_ScopedDefaults": "9376580ed527ebe66f2e0bd5fac5f939d709d927fb1865644d49bc999995211b",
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
    "metric.py:TwoFModel._copy_state_dict": "878715baaa9edd934b3d4ced4c960c860d16872e887b828126fc024dfb076776",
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
    "dependencies.py:_PIP": "b35f5b473ebd8c2272c47644d07d32aa28dafd388b66e946bff2c2ce0d5172c7",
    "dependencies.py:_INLINE_PIP_INSTALL_RE": "55498a9f810818b7825bca368f4068f79d09385526a77073c309c2a90d5c9cfe",
    "dependencies.py:_INLINE_PIP_STOP_RE": "23b371587eeed191e9ad12e23c1429022bf9b2e7467c46f6bc6753e125c17c08",
    "dependencies.py:_PIP_VALUE_FLAGS": "c9f6c87168e4058ca032fad20fcabd86fa3fe244d9b2af80cfd8ba5e82a5e6df",
    "dependencies.py:_MATRIX_EXPR_RE": "4b7bd3657ed818b9209a6a710517afc01621185ebe25540582c0919b495b868f",
    "dependencies.py:require": "7727895b6facb862d29f84c888b9e5a5f6ea8fd0a1dd0635bc30af24f746a8dd",
    "dependencies.py:_resolve_matrix_rows": "38f23b6c7e18fd96b81dbcef9513493c1b50a23f87e1c00e3d471eaf3d6d38fb",
    "dependencies.py:parse_pinned_spec": "4ab375861cf603f35cb99837f331a7e40e7007bee18012bff66034bbcb431ed2",
    "dependencies.py:_check_inline_pip_string": "b48de73f25a2b62060202f61321d0ab2ce90d7ea1a54c8ab5c90e30d700cee33",
    "dependencies.py:_added_terms": "d9a819b0e75544eff6d9ba1134a27c27dde963fe2b407981df2b7bdf8f991ad5",
    "dependencies.py:_command_text": "d4c5af6f68537574beba3ee73cbae543b8a479aabaf16d7f6d48ef9ea6773af5",
    "dependencies.py:_check_pip_argv": "8b3ec3f6533f187f52d56a415cde77aaf914c0ba89117fd896d035451f2f3465",
    "dependencies.py:_check_launcher_command": "d2ff63f85111122e64440027516481a18ed72b13153dd88290dade8931f49b95",
    "dependencies.py:_docstring_nodes": "67b7bbfc4d1088826aed5c34f810fb50b808d149758ac3dbf87b4c5bf190af5e",
    "dependencies.py:_commands": "a924c6f5ab0265dc051ac2ce29f911b4246e0170bad4af566dd11996bf798377",
    "dependencies.py:_cache_is_off": "cb8df77eec12b959ca2cb05b38f634d2f60744093daeecc9b29c7c2afdea9d27",
    "dependencies.py:audit": "0ff180678e00e8c9ceb7501281938a5fb646392ef65cd669ba0c187a3193d9ff",
    "citation.py:git": "e457d074d7e56b473bef3fd076764839cdd33d5e9985783ea741382661233950",
    "citation.py:check_schema": "a04a63ba27bdac0d9b8d6bbe3a23ad7a158dc9f53f986941bf154737aab899ae",
    "citation.py:citation": "5fcd96a07cf8353ba27d5105a52cf73396e1b2d1efbc788b720460b126851089",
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


def _find(body, name):
    for node in body:
        targets = node.targets if isinstance(node, ast.Assign) else []
        if getattr(node, "name", None) == name or any(getattr(t, "id", None) == name for t in targets):
            return node
    raise LookupError(f"No definition of {name}")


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


if __name__ == "__main__":
    unittest.main()
