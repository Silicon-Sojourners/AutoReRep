"""Guest-only project loader appended to the experiment runner."""


def load_project(data):
    import ast
    import importlib.abc
    import importlib.util
    import json
    import sys

    def declaration(node):
        if isinstance(
            node, (ast.Import, ast.ImportFrom, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            return True
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            return False
        # Keep constants and declarative model instances, skip training, data access and scripts.
        for child in ast.walk(node):
            if isinstance(child, ast.Call):
                name = getattr(child.func, "attr", getattr(child.func, "id", ""))
                if not (
                    name[:1].isupper()
                    or name
                    in {
                        "int",
                        "float",
                        "list",
                        "dict",
                        "tuple",
                        "range",
                        "bool",
                        "device",
                        "tensor",
                        "zeros",
                        "ones",
                        "arange",
                        "is_available",
                        "to",
                        "eval",
                    }
                ):
                    return False
        return True

    class Project(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def __init__(self):
            self.modules = {}
            self.packages = set()
            for path, source in json.loads(data["project_files"].tobytes().decode()).items():
                name = path.removesuffix(".py").replace("/", ".")
                if name.endswith(".__init__"):
                    name = name.removesuffix(".__init__")
                    self.packages.add(name)
                self.modules[name] = source
                while "." in name:
                    name = name.rpartition(".")[0]
                    self.packages.add(name)

        def find_spec(self, fullname, path=None, target=None):
            if fullname in self.modules or fullname in self.packages:
                return importlib.util.spec_from_loader(fullname, self, is_package=fullname in self.packages)

        def exec_module(self, module):
            name = module.__name__
            tree = ast.parse(self.modules.get(name, ""))
            tree.body = [n for n in tree.body if declaration(n)]
            # A training script may import dataset or logging packages absent in this image.
            # Skip missing imports only when unused by any retained model or helper definition.
            required = {
                ref.id
                for stmt in tree.body
                if not (
                    isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and stmt.name in {"train", "fit", "main", "evaluate", "test"}
                )
                for ref in ast.walk(stmt)
                if isinstance(ref, ast.Name)
            }
            for stmt in tree.body:
                if not isinstance(stmt, (ast.Import, ast.ImportFrom)) or getattr(stmt, "level", 0):
                    continue
                prefix = getattr(stmt, "module", None)
                for alias in stmt.names[:]:
                    imported = alias.asname or alias.name.split(".")[0]
                    root = (prefix or alias.name).split(".")[0]
                    if (
                        imported not in required
                        and imported != "*"
                        and root != "__future__"
                        and importlib.util.find_spec(root) is None
                    ):
                        stmt.names.remove(alias)
            tree.body = [n for n in tree.body if not isinstance(n, (ast.Import, ast.ImportFrom)) or n.names]
            module.__file__ = (
                "<project>/" + name.replace(".", "/") + ("/__init__.py" if name in self.packages else ".py")
            )
            exec(compile(tree, module.__file__, "exec", dont_inherit=True), module.__dict__)  # noqa: S102 - guest only

        def load(self, name):
            if name not in self.modules and name not in self.packages:
                raise ImportError(f"Unknown project module {name}. Use a module from the project manifest.")
            mod = importlib.import_module(name)
            if mod.__loader__ is not self:
                raise ImportError(f"Project module name {name} conflicts with a runtime package.")
            return mod

    state = read_project_state(data)
    if getattr(load_project, "_source", None) is not data["project_files"]:
        project = Project()
        sys.meta_path.insert(0, project)
        load_project._source = data["project_files"]
        load_project._import = project.load
    return load_project._import, state


def read_project_state(data):
    import torch
    import numpy as np
    from io import BytesIO
    state = None
    if "project_weights" in data:
        stream = BytesIO(data["project_weights"].tobytes())
        if int(data["project_format"]) == 1:
            state = torch.load(stream, map_location="cpu", weights_only=True)
            for field in ("state_dict", "model_state_dict", "model"):
                if isinstance(state, dict) and isinstance(state.get(field), dict):
                    state = state[field]
                    break
        else:
            with np.load(stream, allow_pickle=False) as bundle:
                state = {name: torch.as_tensor(bundle[name]) for name in bundle.files}
        if (
            not isinstance(state, dict)
            or not state
            or not all(
                isinstance(k, str) and isinstance(t, torch.Tensor) and torch.isfinite(t).all()
                for k, t in state.items()
            )
        ):
            raise ValueError("Checkpoint must contain a finite, non-empty tensor state_dict.")
        if all(k.startswith("module.") for k in state):
            state = {k.removeprefix("module."): t for k, t in state.items()}

    return state
