use super::*;
use crate::control::security::audit::NoopAuditEmitter;
use crate::control::security::audit::emitter::test_helpers::CapturingEmitter;
use crate::control::security::identity::AuthMethod;
use crate::control::security::permission::PermissionStore;
use crate::control::security::role::RoleStore;

fn identity() -> AuthenticatedIdentity {
    AuthenticatedIdentity::new_regular(
        7,
        "writer",
        TenantId::new(9),
        AuthMethod::ApiKey,
        Vec::new(),
        None,
        AuthenticatedIdentity::default_database_set(false),
    )
}

fn delta() -> DeltaPushMsg {
    DeltaPushMsg {
        collection: "orders".into(),
        document_id: "order-1".into(),
        delta: Vec::new(),
        peer_id: 1,
        mutation_id: 42,
        device_id: 0,
        delta_signature: [0; 32],
        collection_incarnation: nodedb_types::Hlc::new(1_000, 0),
        checksum: 0,
        valid_from_ms: None,
        valid_until_ms: None,
        interval_only: false,
        device_sent_ms: 0,
        producer_id: 0,
        epoch: 0,
        seq: 0,
    }
}

#[test]
fn ungranted_delta_is_denied_and_audited_once() {
    let identity = identity();
    let permissions = PermissionStore::new();
    let roles = RoleStore::new();
    let audit = CapturingEmitter::new();

    let result =
        authorize_delta_write_with(Some(&identity), "orders", &permissions, &roles, &audit);

    assert_eq!(result, Err(DeltaAuthorizationFailure::PermissionDenied));
    assert_eq!(audit.recorded().len(), 1);
    let frame = permission_denied_delta_reject(&delta()).expect("permission rejection must encode");
    assert_eq!(frame.msg_type, SyncMessageType::DeltaReject);
    let reject: DeltaRejectMsg = frame
        .decode_body()
        .expect("permission rejection must decode");
    assert_eq!(
        reject.compensation,
        Some(CompensationHint::PermissionDenied)
    );
}

#[test]
fn missing_identity_fails_closed_without_audit_principal() {
    let permissions = PermissionStore::new();
    let roles = RoleStore::new();
    let audit = CapturingEmitter::new();

    assert_eq!(
        authorize_delta_write_with(None, "orders", &permissions, &roles, &audit),
        Err(DeltaAuthorizationFailure::IdentityNotEstablished)
    );
    assert!(audit.recorded().is_empty());
}

#[test]
fn write_granted_delta_uses_handshake_identity_tenant() {
    let identity = identity();
    let permissions = PermissionStore::new();
    permissions
        .grant(
            "collection:0:9:orders",
            "user:writer",
            Permission::Write,
            "admin",
            None,
        )
        .expect("in-memory grant must succeed");
    let roles = RoleStore::new();
    let tenant_id = authorize_delta_write_with(
        Some(&identity),
        "orders",
        &permissions,
        &roles,
        &NoopAuditEmitter,
    )
    .expect("write grant must authorize dispatch");

    assert_eq!(tenant_id, TenantId::new(9));
}

/// The role name a JWT carries decides whether its sync session can write
/// anything at all, and it is matched exactly. `read_write` is not a
/// NodeDB role: it parses as a custom role, which grants nothing until
/// something is granted to it. NDB-AQL-29 was that one underscore — the
/// handshake succeeded, every delta was refused, and the client threw the
/// refused writes away.
#[test]
fn a_role_name_outside_the_built_in_set_confers_no_write() {
    let mut identity = identity();
    identity.roles = vec![
        "read_write"
            .parse()
            .expect("role names never fail to parse"),
    ];
    assert_eq!(
        identity.roles,
        vec![crate::control::security::identity::Role::Custom(
            "read_write".into()
        )],
        "an unrecognised name must land in Custom, not silently near-match a built-in"
    );

    assert_eq!(
        authorize_delta_write_with(
            Some(&identity),
            "orders",
            &PermissionStore::new(),
            &RoleStore::new(),
            &NoopAuditEmitter,
        ),
        Err(DeltaAuthorizationFailure::PermissionDenied)
    );
}

/// The spelling that works, pinned beside the one that does not.
#[test]
fn the_readwrite_role_authorizes_every_collection_in_the_tenant() {
    let mut identity = identity();
    identity.roles = vec!["readwrite".parse().expect("role names never fail to parse")];

    let tenant_id = authorize_delta_write_with(
        Some(&identity),
        "orders",
        &PermissionStore::new(),
        &RoleStore::new(),
        &NoopAuditEmitter,
    )
    .expect("readwrite must authorize a sync delta write");
    assert_eq!(tenant_id, TenantId::new(9));
}
