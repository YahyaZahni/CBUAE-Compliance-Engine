# AC-08 Critical Information Assets accessed only by identities entitled to them | CBUAE 7.4.5, 8.6.3 | POL-CIA-03
package cbuae.ac08

import rego.v1

import data.cbuae.lib

cia_access contains a if {
	some a in input.authentications
	a.server
	lib.cia(a.dst_asset)
}

scope contains a.identity if some a in cia_access

# every grant (also one revoked during the period) of the identities in scope
grants := {id: es |
	some id in scope
	es := [e | some e in input.entitlements; e.identity == id]
}

entitled_at(id, asset, t) if {
	some e in grants[id]
	lib.asset_of(e.entitlement) == asset
	e.granted_at <= t
	e.revoked_at > t
}

violations contains {"entity": a.identity, "detail": sprintf("%s@%d", [a.dst_asset, a.t])} if {
	some a in cia_access
	not entitled_at(a.identity, a.dst_asset, a.t)
}
