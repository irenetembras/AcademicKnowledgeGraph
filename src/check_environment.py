
from owlready2 import (
    get_ontology,
    Thing,
    sync_reasoner_pellet
)

# Create a temporary ontology
onto = get_ontology("http://example.org/environment_test.owl")

with onto:

    class Person(Thing):
        pass

    class Student(Person):
        pass

    class UniversityStudent(Student):
        pass

    class AcademicPerson(Person):
        equivalent_to = [Student]

    student = UniversityStudent("student_001")

print("Before reasoning:")
print(student.is_a)

# Execute the Pellet reasoner
with onto:
    sync_reasoner_pellet(
        infer_property_values=True,
        infer_data_property_values=True
    )

print("\nAfter reasoning:")
print(student.is_a)

assert AcademicPerson in student.INDIRECT_is_a

print("\nSUCCESS: Pellet reasoning is working correctly.")
