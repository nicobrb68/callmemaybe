NAME        = callmemaybe
PYTHON      = uv run python
MODULE      = src
INPUT_DIR   = data/input
OUTPUT_DIR  = data/output

FUNCTIONS   = $(INPUT_DIR)/function_definitions.json
TESTS       = $(INPUT_DIR)/function_calling_tests.json
RESULTS     = $(OUTPUT_DIR)/function_calling_results.json

all: run

install:
	uv sync
	uv add flake8 mypy

run:
	@mkdir -p $(OUTPUT_DIR)
	$(PYTHON) -m $(MODULE) --functions_definition $(FUNCTIONS) --input $(TESTS) --output $(RESULTS)


debug:
	$(PYTHON) -m pdb -m $(MODULE)

clean:
	rm -rf __pycache__
	rm -rf $(MODULE)/__pycache__
	rm -rf .mypy_cache
	rm -rf .pytest_cache

fclean: clean
	rm -rf $(OUTPUT_DIR)/*

lint:
lint:
	$(PYTHON) -m flake8 $(MODULE)
	$(PYTHON) -m mypy --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs --disallow-incomplete-defs --no-implicit-optional $(MODULE)

lint-strict:
	$(PYTHON) -m flake8 $(MODULE)
	$(PYTHON) -m mypy --strict $(MODULE)

re: fclean all

.PHONY: all run install debug clean fclean lint lint-strict re