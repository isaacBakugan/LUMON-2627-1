# Nombre del integrante: Diego Mendez
# Cédula del integrante: 30830746

import argparse
import importlib.util
import json
import os
import random
import statistics

BITS_PER_VARIABLE = 16
DEFAULT_SIZE = 10
DEFAULT_THRESHOLD = 0.05
DEFAULT_GENERATIONS = 500
DEFAULT_MUTATION = 1.0

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def load_function(path):
    """Import a function file (BOUNDS, VARIABLE_COUNT, fitness) from a path."""
    if not os.path.isabs(path) and not os.path.exists(path):
        path = os.path.join(SCRIPT_DIR, path)
    if not os.path.exists(path):
        raise FileNotFoundError("No se encontro el archivo de funcion: " + path)
    spec = importlib.util.spec_from_file_location("fitness_module", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ("BOUNDS", "VARIABLE_COUNT", "fitness"):
        if not hasattr(module, name):
            raise ValueError("El archivo de funcion debe definir " + name)
    return module


class Population:
    def __init__(self, function_path, size=DEFAULT_SIZE, threshold=DEFAULT_THRESHOLD,
                 max_generations=DEFAULT_GENERATIONS, mutation=DEFAULT_MUTATION):
        if size < 2:
            raise ValueError("El tamano de la poblacion debe ser al menos 2.")
        self.function_path = function_path
        self.function = load_function(function_path)
        self.size = size
        self.threshold = threshold
        self.max_generations = max_generations
        self.mutation = mutation
        self.generations_elapsed = 0
        self.total_bits = BITS_PER_VARIABLE * self.function.VARIABLE_COUNT
        self.genes = [self.random_genes() for _ in range(size)]

    # ---- representation ----
    def random_genes(self):
        return "".join(random.choice("01") for _ in range(self.total_bits))

    def decode(self, genes):
        low, high = self.function.BOUNDS
        top = 2 ** BITS_PER_VARIABLE - 1
        values = []
        for i in range(self.function.VARIABLE_COUNT):
            chunk = genes[i * BITS_PER_VARIABLE:(i + 1) * BITS_PER_VARIABLE]
            values.append(low + (high - low) * int(chunk, 2) / top)
        return values

    def evaluate(self, genes):
        return self.function.fitness(*self.decode(genes))

    # ---- evolution ----
    def select(self, scores):
        a, b = random.sample(range(self.size), 2)
        return self.genes[a] if scores[a] >= scores[b] else self.genes[b]

    def crossover(self, mom, dad):
        point = random.randint(1, self.total_bits - 1)
        return mom[:point] + dad[point:]

    def mutate(self, genes):
        probability = min(1.0, self.mutation / self.total_bits)
        bits = []
        for bit in genes:
            if random.random() < probability:
                bit = "1" if bit == "0" else "0"
            bits.append(bit)
        return "".join(bits)

    def stats(self):
        scores = [self.evaluate(g) for g in self.genes]
        return max(scores), statistics.median(scores), min(scores)

    def has_converged(self):
        best, _, worst = self.stats()
        return best - worst < self.threshold

    def step(self):
        scores = [self.evaluate(g) for g in self.genes]
        best_index = scores.index(max(scores))
        new_genes = [self.genes[best_index]]  # elitism
        while len(new_genes) < self.size:
            child = self.crossover(self.select(scores), self.select(scores))
            new_genes.append(self.mutate(child))
        self.genes = new_genes
        self.generations_elapsed += 1

    def train(self, verbose=True):
        """Run until max_generations or convergence, printing stats each generation."""
        while self.generations_elapsed < self.max_generations:
            if self.has_converged():
                print("Poblacion convergida (diferencia < umbral).")
                break
            self.step()
            if verbose:
                best, median, worst = self.stats()
                print("Generacion %d | maximo: %.6f | mediana: %.6f | minimo: %.6f"
                      % (self.generations_elapsed, best, median, worst))

    # ---- persistence and display ----
    def sorted_members(self):
        members = [{"variables": [round(v, 6) for v in self.decode(g)],
                    "fitness": round(self.evaluate(g), 6),
                    "genes": g} for g in self.genes]
        members.sort(key=lambda m: m["fitness"], reverse=True)
        return members

    def to_dict(self):
        return {
            "function": os.path.basename(self.function_path),
            "parameters": {
                "population_size": self.size,
                "difference_threshold": self.threshold,
                "max_generations": self.max_generations,
                "mutation_variability": self.mutation,
                "generations_elapsed": self.generations_elapsed,
            },
            "members": self.sorted_members(),
        }

    def save(self, path):
        with open(path, "w", encoding="utf-8") as file:
            json.dump(self.to_dict(), file, indent=2)

    @classmethod
    def load(cls, path, function_path=None):
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)
        params = data["parameters"]
        population = cls(function_path or data["function"],
                         params["population_size"], params["difference_threshold"],
                         params["max_generations"], params["mutation_variability"])
        population.generations_elapsed = params["generations_elapsed"]
        population.genes = [m["genes"] for m in data["members"]]
        return population

    def show(self):
        print("\n=== Parametros ===")
        print("Funcion:                %s" % os.path.basename(self.function_path))
        print("Tamano de la poblacion: %d" % self.size)
        print("Umbral de diferencia:   %s" % self.threshold)
        print("Generaciones:           %d (maximo %d)"
              % (self.generations_elapsed, self.max_generations))
        print("Variabilidad mutacion:  %s" % self.mutation)
        print("\n=== Miembros (de mejor a peor) ===")
        for i, member in enumerate(self.sorted_members(), 1):
            print("%2d. variables = %s | funcion = %.6f"
                  % (i, member["variables"], member["fitness"]))


def ask(prompt, default, cast):
    text = input("%s [%s]: " % (prompt, default)).strip()
    if not text:
        return default
    try:
        return cast(text)
    except ValueError:
        print("Valor invalido, se usa el valor por defecto.")
        return default


def menu():
    population = None
    while True:
        print("\n1. Crear poblacion nueva")
        print("2. Cargar poblacion desde archivo")
        print("3. Entrenar poblacion actual")
        print("4. Guardar poblacion actual")
        print("5. Mostrar poblacion actual")
        print("0. Salir")
        option = input("Opcion: ").strip()
        try:
            if option == "1":
                function_path = ask("Archivo de funcion", "funcion_a_3.py", str)
                population = Population(
                    function_path,
                    ask("Tamano de la poblacion", DEFAULT_SIZE, int),
                    ask("Umbral de diferencia", DEFAULT_THRESHOLD, float),
                    ask("Maximo de generaciones", DEFAULT_GENERATIONS, int),
                    ask("Variabilidad de la mutacion", DEFAULT_MUTATION, float))
                print("Poblacion creada.")
            elif option == "2":
                population = Population.load(input("Archivo de poblacion: ").strip())
                population.show()
            elif option == "3" and population:
                extra = ask("Generaciones adicionales", 0, int)
                if extra > 0:
                    population.max_generations = population.generations_elapsed + extra
                population.train()
                population.show()
            elif option == "4" and population:
                population.save(input("Archivo de destino: ").strip())
                print("Guardado.")
            elif option == "5" and population:
                population.show()
            elif option == "0":
                break
            else:
                print("Opcion no valida o no hay poblacion cargada.")
        except (OSError, ValueError, KeyError) as error:
            print("Error:", error)


def main():
    parser = argparse.ArgumentParser(description="Algoritmo genetico")
    parser.add_argument("--function", help="archivo .py con la funcion")
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--generations", type=int, default=DEFAULT_GENERATIONS)
    parser.add_argument("--mutation", type=float, default=DEFAULT_MUTATION)
    parser.add_argument("--output", help="archivo JSON donde guardar el resultado")
    args = parser.parse_args()

    if args.function:
        population = Population(args.function, args.size, args.threshold,
                                args.generations, args.mutation)
        population.train()
        population.show()
        if args.output:
            population.save(args.output)
    else:
        menu()


if __name__ == "__main__":
    main()
