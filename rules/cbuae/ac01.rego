# AC-01 Segregation of duties | CBUAE 7.4.2, 8.6.3 | POL-AC-02
package cbuae.ac01

import rego.v1

import data.cbuae.lib

scope contains id if some id in lib.held_ids

violations contains {"entity": id, "detail": sprintf("%s+%s", [pair[0], pair[1]])} if {
	some id, names in lib.held_by
	some pair in input.params.sod_pairs
	pair[0] in names
	pair[1] in names
}
